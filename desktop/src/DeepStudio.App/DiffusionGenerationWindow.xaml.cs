using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class DiffusionGenerationWindow : Window
{
    private sealed record SourceImage(string Id, string Path, string Split, string ImageClass, int Defects)
    {
        public string File => System.IO.Path.GetFileName(Path);
    }
    private sealed record Sample(string Id, string Status, string Path, string Mask, string Defects, bool Published)
    {
        public string Review => Published ? "추가됨" : Status switch
        { "approved" => "승인", "rejected" => "제외", _ => "보류" };
    }
    private readonly Workspace workspace;
    private string[] classes = [];
    private string[] sourcePaths = [];
    private readonly Dictionary<string, byte[]> drawn = new(StringComparer.OrdinalIgnoreCase);
    private bool working;
    private bool loadingBatches;

    internal DiffusionGenerationWindow(Workspace workspace)
    {
        this.workspace = workspace;
        InitializeComponent();
        DataContext = workspace;
        RunName.Text = DateTime.Now.ToString("'run_'yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        Loaded += async (_, _) => await Work(() => Refresh());
        Closing += (_, args) => args.Cancel = working;
    }

    private static string Field(JsonElement row, string name) =>
        row.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";

    private static string[] Strings(JsonElement row, string name) =>
        row.GetProperty(name).EnumerateArray().Select(value => value.GetString() ?? "").ToArray();

    private static string ItemTag(object sender) => ((FrameworkElement)sender).Tag as string ?? "";

    private static string Choice(ComboBox box) => box.SelectedItem as string ?? "";

    private static string SelectedTag(ComboBox box) => box.SelectedItem is ComboBoxItem item ? ItemTag(item) : "";

    private static string Required(string value, string message) =>
        value.Length != 0 ? value : throw new InvalidOperationException(message);

    private static int Number(TextBox field, int minimum, int maximum) =>
        int.TryParse(field.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var result) &&
        result >= minimum && result <= maximum ? result :
        throw new InvalidDataException($"{field.ToolTip}에 {minimum}~{maximum} 사이 정수를 입력하세요.");

    private static double Decimal(TextBox field, double minimum, double maximum) =>
        double.TryParse(field.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var result) &&
        result >= minimum && result <= maximum ? result :
        throw new InvalidDataException($"{field.ToolTip}에 {minimum}~{maximum} 사이 값을 입력하세요.");

    private async Task Work(Func<Task> action)
    {
        if (working)
            return;
        working = true;
        Stages.IsEnabled = false;
        Notice.Text = "";
        try { await action(); }
        catch (Exception error) { Notice.Text = error.Message; }
        finally
        {
            working = false;
            Stages.IsEnabled = true;
        }
    }

    private Task<JsonElement> Read(string action, params (string Key, object? Value)[] values)
    {
        var request = values.ToDictionary(item => item.Key, item => item.Value);
        request["project_path"] = workspace.ProjectPath;
        request["action"] = action;
        return workspace.RequestAsync("diffgen_page", request);
    }

    private async Task<JsonElement> Run(string kind, params (string Key, object? Value)[] values)
    {
        var request = values.ToDictionary(item => item.Key, item => item.Value);
        request["kind"] = kind;
        request["project_path"] = workspace.ProjectPath;
        Notice.Text = "확산 생성 작업 중";
        var result = await workspace.RunWorkspaceJobAsync(request, Notice.Text, entry =>
        {
            if (Field(entry, "event") == "log_message" && entry.TryGetProperty("args", out var args) &&
                args.ValueKind == JsonValueKind.Array && args.GetArrayLength() > 0)
            {
                TrainingLog.AppendText(args[0].GetString() + Environment.NewLine);
                TrainingLog.ScrollToEnd();
            }
        });
        if (result.Status == "cancelled")
            throw new OperationCanceledException("작업을 중지했습니다.");
        return result.Output;
    }

    private Task<JsonElement> Manage(string operation, params (string Key, object? Value)[] values) =>
        Run("gen_studio_manage", [("operation", operation), .. values]);

    private async Task Refresh(string? selectedBatch = null)
    {
        var state = await Read("state");
        classes = Strings(state, "classes");
        ClassesText.Text = classes.Length == 0
            ? "불량 생성에 쓸 클래스 이름을 추가하거나 프로젝트를 가져오세요."
            : string.Join("    ", classes.Select((name, index) => $"{index + 1} {name}"));
        var selectedImage = (ImagesGrid.SelectedItem as SourceImage)?.Id;
        var images = state.GetProperty("images").EnumerateArray().Select(row =>
            new SourceImage(Field(row, "id"), Field(row, "path"), Field(row, "split"), Field(row, "image_class"),
                row.TryGetProperty("defects", out var defects) ? defects.GetInt32() : 0)).ToArray();
        ImagesGrid.ItemsSource = images;
        ImagesGrid.SelectedItem = images.FirstOrDefault(row => row.Id == selectedImage);

        var runs = state.GetProperty("runs").EnumerateObject().ToArray();
        SetChoices(ResumeRun, runs.Select(run => run.Name), first: false);
        SetChoices(GeneratorRun, runs.Where(run => run.Value.EnumerateArray().Any(value => value.GetString() == "best"))
                                     .Select(run => run.Name));
        SetChoices(GenImageClass, ["", .. Strings(state, "image_classes")]);
        GenClasses.ItemsSource = classes;

        loadingBatches = true;
        try { SetChoices(Batches, Strings(state, "batches"), selectedBatch); }
        finally { loadingBatches = false; }
        await ReadBatch();
    }

    private static void SetChoices(ComboBox box, IEnumerable<string> items, string? selected = null, bool first = true)
    {
        var current = selected ?? Choice(box);
        var options = items.ToArray();
        box.ItemsSource = options;
        if (options.Contains(current))
            box.SelectedItem = current;
        else
            box.SelectedIndex = first && options.Length != 0 ? 0 : -1;
    }

    private async void ImportProject(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        var answer = await Manage("import");
        await Refresh();
        Notice.Text = $"프로젝트에서 이미지 {answer.GetProperty("count").GetInt32()}장을 가져왔습니다.";
    });

    private async void AddFolder(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        var folder = new OpenFolderDialog { Title = "확산 학습 이미지 폴더 선택" };
        if (folder.ShowDialog(this) != true)
            return;
        var answer = await Manage("folder", ("folder", folder.FolderName), ("split", ItemTag(sender)),
                                            ("image_class", ImageClass.Text.Trim()));
        await Refresh();
        Notice.Text = $"이미지 {answer.GetProperty("count").GetInt32()}장을 추가했습니다.";
    });

    private async void AddClass(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        var name = Required(DefectClass.Text.Trim(), "새 불량 클래스의 이름을 입력하세요.");
        await Manage("add_class", ("name", name));
        DefectClass.Clear();
        await Refresh();
        Notice.Text = $"불량 클래스 {name} 등록을 완료했습니다.";
    });

    private SourceImage SelectedSource() => ImagesGrid.SelectedItem as SourceImage ??
        throw new InvalidOperationException("데이터 탭에서 이미지를 선택하세요.");

    private string[] SourceIds()
    {
        var ids = ImagesGrid.SelectedItems.Cast<SourceImage>().Select(x => x.Id).ToArray();
        return ids.Length != 0 ? ids : throw new InvalidOperationException("이미지를 선택하세요.");
    }

    private async void EditLabel(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        var entry = SelectedSource();
        if (classes.Length == 0)
            throw new InvalidOperationException("불량 클래스를 먼저 추가하세요.");
        var label = await Read("label", ("image_id", entry.Id));
        var pixels = Convert.FromBase64String(Field(label, "indices_b64"));
        var editor = new GenerationMaskWindow(entry.Path, label.GetProperty("width").GetInt32(),
            label.GetProperty("height").GetInt32(), pixels, ["배경", .. classes], 1) { Owner = this };
        if (editor.ShowDialog() != true)
            return;
        await Manage("save_label", ("image_id", entry.Id),
            ("indices_b64", Convert.ToBase64String(editor.Pixels.Span)));
        await Refresh();
        Notice.Text = "작업 공간에 라벨을 저장했습니다.";
    });

    private async void ChangeSplit(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        await Manage("split", ("ids", SourceIds()), ("split", ItemTag(sender)));
        await Refresh();
        Notice.Text = "선택 이미지의 분할을 변경했습니다.";
    });

    private async void RemoveImages(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        var ids = SourceIds();
        if (MessageBox.Show(this, $"선택 이미지 {ids.Length}장의 작업 공간 라벨과 등록을 삭제할까요? 원본 파일은 보존됩니다.",
                            "작업 공간에서 제외", MessageBoxButton.OKCancel) != MessageBoxResult.OK)
            return;
        await Manage("remove", ("ids", ids));
        await Refresh();
        Notice.Text = "작업 공간에서 선택 이미지를 제외했습니다.";
    });

    private async void StartTrain(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        var resume = ItemTag(sender) == "resume";
        var run = resume ? Required(Choice(ResumeRun), "이어서 학습할 실행을 선택하세요.")
                         : Required(RunName.Text.Trim(), "새 실행 이름을 입력하세요.");
        var settings = new
        {
            resume, patch = Number(TrainPatch, 32, 1024), @base = Number(TrainWidth, 8, 256),
            steps = Number(TrainSteps, 1, 10000000), batch = Number(TrainBatch, 1, 256),
            lr = Decimal(TrainRate, .0000001, 1), device = SelectedTag(TrainDevice)
        };
        TrainingLog.Clear();
        var result = await Run("gen_studio_train", ("run", run), ("settings", settings));
        await Refresh();
        Notice.Text = $"학습 완료 · {Field(result, "best")}";
    });

    private void SetSources(string[] paths)
    {
        sourcePaths = paths;
        BaseText.Text = paths.Length > 1 ? $"{paths.Length}장 · {Path.GetFileName(paths[0])}" : Path.GetFileName(paths[0]);
    }

    private async void PickDataBase(object sender, RoutedEventArgs e) =>
        await Work(() =>
        {
            if (ImagesGrid.SelectedItems.Count == 0)
                throw new InvalidOperationException("데이터 탭에서 원본 이미지를 선택하세요.");
            SetSources(ImagesGrid.SelectedItems.Cast<SourceImage>().Select(item => item.Path).ToArray());
            return Task.CompletedTask;
        });

    private void PickBase(object sender, RoutedEventArgs e)
    {
        var file = new OpenFileDialog { Multiselect = true,
            Filter = "이미지|*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff|모든 파일|*.*" };
        if (file.ShowDialog(this) == true)
            SetSources(file.FileNames);
    }

    private async void DrawRegions(object sender, RoutedEventArgs e) => await Work(() =>
    {
        var path = Required(sourcePaths.FirstOrDefault() ?? "", "먼저 원본 이미지를 선택하세요.");
        if (classes.Length == 0)
            throw new InvalidOperationException("불량 클래스를 먼저 추가하세요.");
        var image = GenerationMaskWindow.ReadImage(path);
        var settings = drawn.TryGetValue(path, out var pixels) ? pixels : new byte[checked(image.PixelWidth * image.PixelHeight)];
        var editor = new GenerationMaskWindow(path, image.PixelWidth, image.PixelHeight, settings,
            ["배경", .. classes], 1) { Owner = this, Title = "불량을 생성할 영역" };
        if (editor.ShowDialog() == true)
        {
            var mask = editor.Pixels.ToArray();
            if (mask.Any(value => value != 0))
                drawn[path] = mask;
            else
                drawn.Remove(path);
            Notice.Text = $"직접 그린 생성 요청 {drawn.Count}장을 저장했습니다.";
        }
        return Task.CompletedTask;
    });

    private void ClearDrawn(object sender, RoutedEventArgs e)
    {
        drawn.Clear();
        Notice.Text = "직접 그린 생성 요청을 비웠습니다.";
    }

    private async void StartGenerate(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        var run = Required(Choice(GeneratorRun), "먼저 생성 모델을 학습하세요.");
        var mode = SelectedTag(GenMode);
        var values = new Dictionary<string, object?>
        {
            ["mode"] = mode is "drawn" or "defect" ? "defect" : "similar",
            ["steps"] = Number(GenSteps, 1, 1000), ["seed"] = Number(GenSeed, 0, int.MaxValue),
            ["guidance"] = Decimal(GenGuidance, 0, 20), ["count"] = Number(GenCount, 1, 100),
            ["device"] = SelectedTag(TrainDevice), ["image_class"] = Choice(GenImageClass)
        };
        if (mode != "noise")
        {
            if (mode == "drawn")
            {
                if (drawn.Count == 0)
                    throw new InvalidOperationException("불량을 넣을 영역을 먼저 그리세요.");
                values["drawn"] = drawn.Select(item => new { @base = item.Key,
                    indices_b64 = Convert.ToBase64String(item.Value) }).ToArray();
            }
            else if (mode == "defect")
            {
                if (sourcePaths.Length == 0)
                    throw new InvalidOperationException("먼저 원본 이미지를 선택하세요.");
                values["bases"] = sourcePaths;
                values["per_image"] = Number(GenPerImage, 1, 254);
                values["classes"] = GenClasses.SelectedItems.Cast<string>().ToArray();
            }
            else
            {
                if (sourcePaths.Length == 0)
                    throw new InvalidOperationException("먼저 참조 이미지를 선택하세요.");
                values["references"] = sourcePaths;
                values["strength"] = Decimal(GenStrength, .01, 1);
            }
        }
        else
        {
            values["size"] = new[] { Number(GenWidth, 16, 10000), Number(GenHeight, 16, 10000) };
        }
        var result = await Run("gen_studio_generate", ("run", run), ("request", values));
        await Refresh(Path.GetFileName(Field(result, "batch")));
        Stages.SelectedIndex = 3;
        Notice.Text = $"이미지 {result.GetProperty("count").GetInt32()}장을 생성했습니다.";
    });

    private async Task ReadBatch()
    {
        ResultImage.Source = ResultMask.Source = null;
        var batch = Choice(Batches);
        if (batch.Length == 0)
        {
            Samples.ItemsSource = null;
            return;
        }
        var selected = (Samples.SelectedItem as Sample)?.Id;
        var result = await Read("batch", ("batch", batch));
        var items = result.GetProperty("items").EnumerateArray().Select(row =>
            new Sample(Field(row, "id"), Field(row, "status"), Field(row, "image"), Field(row, "mask"),
                       string.Join(", ", row.GetProperty("defects").EnumerateArray().Select(item => Field(item, "class_name")).Distinct()),
                       row.GetProperty("already_published").GetBoolean())).ToArray();
        Samples.ItemsSource = items;
        Samples.SelectedItem = items.FirstOrDefault(item => item.Id == selected) ?? items.FirstOrDefault();
    }

    private async void BatchChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!loadingBatches && IsLoaded)
            await Work(ReadBatch);
    }

    private void SampleChanged(object sender, SelectionChangedEventArgs e)
    {
        ResultImage.Source = ResultMask.Source = null;
        if (Samples.SelectedItem is not Sample sample)
            return;
        try
        {
            ResultImage.Source = GenerationMaskWindow.ReadImage(sample.Path);
            var mask = GenerationMaskWindow.ReadImage(sample.Mask);
            if (mask.Format != PixelFormats.Gray8 && mask.Format != PixelFormats.Indexed8)
                throw new InvalidDataException("생성 라벨은 8비트 마스크여야 합니다.");
            var pixels = new byte[checked(mask.PixelWidth * mask.PixelHeight)];
            mask.CopyPixels(pixels, mask.PixelWidth, 0);
            Color[] accent = [Colors.Cyan, Colors.DeepPink, Colors.Gold, Colors.LawnGreen, Colors.Coral, Colors.Violet];
            var colors = Enumerable.Range(0, 256)
                .Select(index => index is 0 or 255 ? Colors.Black : accent[(index - 1) % accent.Length]).ToArray();
            ResultMask.Source = BitmapSource.Create(mask.PixelWidth, mask.PixelHeight, 96, 96,
                PixelFormats.Indexed8, new BitmapPalette(colors), pixels, mask.PixelWidth);
        }
        catch (Exception error) { Notice.Text = error.Message; }
    }

    private string[] SampleIds()
    {
        var ids = Samples.SelectedItems.Cast<Sample>().Select(item => item.Id).ToArray();
        return ids.Length != 0 ? ids : throw new InvalidOperationException("검수할 생성 이미지를 선택하세요.");
    }

    private async void ChangeReview(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        await Manage("review", ("batch", Choice(Batches)), ("ids", SampleIds()), ("status", ItemTag(sender)));
        await ReadBatch();
        Notice.Text = "선택 이미지의 검수 상태를 저장했습니다.";
    });

    private async void Publish(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        var ids = Samples.Items.Cast<Sample>().Where(item => item.Status == "approved" && !item.Published)
                         .Select(item => item.Id).ToArray();
        if (ids.Length == 0)
            throw new InvalidOperationException("승인했고 프로젝트에 추가하지 않은 항목이 없습니다.");
        var result = await Manage("publish", ("batch", Choice(Batches)), ("ids", ids), ("split", ItemTag(sender)));
        await ReadBatch();
        Notice.Text = $"프로젝트에 파일 {result.GetProperty("paths").GetArrayLength()}개를 추가했습니다.";
    });

    private async void CancelJob(object sender, RoutedEventArgs e)
    {
        try { await workspace.CancelAsync(); }
        catch (Exception error) { Notice.Text = error.Message; }
    }
}
