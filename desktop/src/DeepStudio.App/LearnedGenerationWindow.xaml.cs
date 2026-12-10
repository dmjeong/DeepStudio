using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class LearnedGenerationWindow : Window
{
    private sealed record Entry(string Id, string Name, JsonElement Value);
    private sealed record Checkpoint(string Id, string Step, string Epoch, string Train, string Val, string Defect, string Background);
    private readonly Workspace workspace;
    private JsonElement state;
    private JsonElement sample;
    private object? requestedMask;
    private object? reviewedMask;
    private string requestedImage = "";
    private string resultPath = "";
    private bool setting;
    private bool running;
    private int previewVersion;

    internal LearnedGenerationWindow(Workspace workspace)
    {
        this.workspace = workspace;
        InitializeComponent();
        Loaded += async (_, _) => await Guard(async () =>
        {
            await Refresh();
            ReadSettings(state.GetProperty("settings"));
        });
    }

    private async Task Refresh(string? item = null, string? selectSample = null)
    {
        state = await Request("state");
        setting = true;
        try
        {
            var selectedClass = ItemClass.SelectedItem as string;
            ItemClass.ItemsSource = state.GetProperty("classes").EnumerateArray().Select(value => value.GetString() ?? "").ToArray();
            ItemClass.SelectedItem = selectedClass;
            var items = Rows("items").Where(row => !row.GetProperty("archived").GetBoolean());
            Assign(Items, items, row => Field(row, "name"), item);
            RefreshItem(selectSample);
        }
        finally { setting = false; }
        await RefreshPreviews();
    }

    private void RefreshItem(string? selectSample = null)
    {
        var active = Items.SelectedItem as Entry;
        ItemName.Text = active?.Name ?? "";
        ItemClass.SelectedItem = active is null ? null : Field(active.Value, "class_name");
        var images = ItemRows("images");
        Assign(Images, images, row => $"{Path.GetFileName(Field(row, "source"))} · {Field(row, "role")} / {Field(row, "split")} · {Field(row, "group")}");
        Assign(Normals, images.Where(row => Field(row, "role") == "normal"), row => Path.GetFileName(Field(row, "source")));
        Assign(Datasets, ItemRows("datasets"), row => $"{Created(row)} · {row.GetProperty("image_count").GetInt32()}장");
        Assign(Models, ItemRows("models"), row => $"{Created(row)} · {Field(row, "status")}");
        Assign(GenerateModel, ItemRows("models").Where(row => row.GetProperty("can_generate").GetBoolean()),
            row => $"{Created(row)} · {Field(row, "status")}");
        Assign(ReviewSamples, ItemRows("samples"), row => $"Seed {Display(row, "seed")} · {Field(row.GetProperty("review"), "status")}", selectSample);
        if (Selected(Normals) != requestedImage)
        {
            requestedMask = null;
            requestedImage = "";
        }
        ShowCheckpoints();
    }

    private async Task RefreshPreviews()
    {
        await LoadSelectedSample();
        ImagePreview.Source = null;
        NormalPreview.Source = null;
        if (Images.SelectedItem is Entry image)
            await Preview(image.Id, ImagePreview);
        if (Normals.SelectedItem is Entry normal)
            await Preview(normal.Id, NormalPreview);
    }

    private static void Assign(Selector control, IEnumerable<JsonElement> values, Func<JsonElement, string> caption,
                               string? selected = null)
    {
        selected ??= Selected(control);
        var rows = values.Select(row => new Entry(Field(row, "id"), caption(row), row)).ToArray();
        control.ItemsSource = rows;
        control.SelectedItem = rows.FirstOrDefault(row => row.Id == selected) ?? rows.LastOrDefault();
    }

    private IEnumerable<JsonElement> Rows(string key) => state.GetProperty(key).EnumerateArray();
    private IEnumerable<JsonElement> ItemRows(string key) => Rows(key).Where(row => Field(row, "item_id") == Selected(Items));
    private static string Selected(Selector control) => (control.SelectedItem as Entry)?.Id ?? "";
    private static string Required(Selector control, string message) => Selected(control) is { Length: > 0 } id
        ? id : throw new InvalidOperationException(message);
    private static string Choice(ComboBox control) => ((ComboBoxItem)control.SelectedItem).Tag.ToString() ?? "";
    private static string ControlTag(object sender) => ((FrameworkElement)sender).Tag?.ToString() ?? "";
    private static string Field(JsonElement row, string key) =>
        row.ValueKind == JsonValueKind.Object && row.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? "" : "";
    private static string Display(JsonElement row, string key) =>
        row.TryGetProperty(key, out var value) && value.ValueKind != JsonValueKind.Null ? value.ToString() : "—";
    private static string Created(JsonElement row) => row.TryGetProperty("created_at", out var value) && value.TryGetDouble(out var seconds)
        ? DateTimeOffset.UnixEpoch.AddSeconds(seconds).ToLocalTime().ToString("MM-dd HH:mm:ss") : Field(row, "id");

    private void ItemChanged(object sender, SelectionChangedEventArgs e)
    {
        if (setting || state.ValueKind != JsonValueKind.Object)
            return;
        setting = true;
        try { RefreshItem(); }
        finally { setting = false; }
        _ = Guard(RefreshPreviews);
    }

    private async void ChangeItem(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        string operation = ControlTag(sender);
        bool archive = operation == "archive";
        string? current = operation == "new" ? null : Required(Items, "변경할 불량 항목을 선택하세요.");
        string name = archive && Items.SelectedItem is Entry selected ? selected.Name : ItemName.Text.Trim();
        string? className = archive && Items.SelectedItem is Entry active ? Field(active.Value, "class_name") : ItemClass.SelectedItem as string;
        if (name.Length == 0 || string.IsNullOrEmpty(className))
            throw new InvalidOperationException("항목 이름과 프로젝트 클래스를 선택하세요.");
        var row = await Manage("item", new { name, class_name = className, item_id = current, archived = archive });
        await Refresh(Field(row, "id"));
        Status.Text = archive ? "항목을 보관했습니다." : "항목을 저장했습니다.";
    });

    private void PickFolder(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFolderDialog();
        if (dialog.ShowDialog(this) != true)
            return;
        var target = ControlTag(sender) switch { "MaskFolder" => MaskFolder, "Base" => Base, _ => DataFolder };
        target.Text = dialog.FolderName;
    }

    private void PickFile(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog { Filter = "PNG 마스크|*.png" };
        if (dialog.ShowDialog(this) == true)
            Allowed.Text = dialog.FileName;
    }

    private async void ImportImages(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        var data = await Manage("import", new
        {
            item_id = Required(Items, "먼저 불량 항목을 만드세요."),
            folder = DataFolder.Text.Trim(), masks = MaskFolder.Text.Trim(),
            role = Choice(Role), split = Choice(Split), group = BatchGroup.Text.Trim(),
        });
        await Refresh();
        Status.Text = $"실제 이미지 {Display(data, "imported")}장을 가져왔습니다.";
    });

    private async void SelectImage(object sender, SelectionChangedEventArgs e)
    {
        if (!setting && Images.SelectedItem is Entry row)
            await Guard(async () => await Preview(row.Id, ImagePreview));
    }

    private async void SelectNormal(object sender, SelectionChangedEventArgs e)
    {
        if (setting)
            return;
        requestedImage = "";
        requestedMask = null;
        if (Normals.SelectedItem is Entry row)
            await Guard(async () => await Preview(row.Id, NormalPreview));
    }

    private async Task Preview(string id, Image image)
    {
        int version = ++previewVersion;
        var row = await Request("image", ("image_id", id));
        if (version == previewVersion && (image == NormalPreview ? Selected(Normals) : Selected(Images)) == id)
            image.Source = GenerationMaskWindow.ReadImage(Field(row, "image"));
    }

    private GenerationMaskWindow Editor(JsonElement dimensions, JsonElement mask, string path, string className)
    {
        int width = dimensions.GetProperty("width").GetInt32(), height = dimensions.GetProperty("height").GetInt32();
        byte[] pixels = mask.ValueKind == JsonValueKind.Object
            ? Convert.FromBase64String(Field(mask, "indices_b64")) : new byte[checked(width * height)];
        return new GenerationMaskWindow(path, width, height, pixels,
            ["배경", string.IsNullOrEmpty(className) ? "불량" : className], 1) { Owner = this };
    }

    private async void EditSourceMask(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        if (Images.SelectedItem is not Entry selected || Field(selected.Value, "role") != "defect")
            throw new InvalidOperationException("마스크를 표시할 실제 불량 이미지를 선택하세요.");
        var row = await Request("image", ("image_id", selected.Id));
        var editor = Editor(row, row.GetProperty("mask"), Field(row, "image"), ItemClass.SelectedItem as string ?? "");
        if (editor.ShowDialog() != true)
            return;
        await Manage("mask", new { image_id = selected.Id, mask = editor.BinaryMask() });
        await Refresh();
        Status.Text = "실제 불량의 정답 마스크를 저장했습니다.";
    });

    private async void Freeze(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        await Manage("freeze", new { item_id = Required(Items, "불량 항목을 선택하세요.") });
        await Refresh();
        Status.Text = "실제 Train·Val의 학습 데이터 버전을 고정했습니다.";
    });

    private object Recipe() => new
    {
        base_model = Base.Text.Trim(),
        prompt = Prompt.Text.Trim(),
        steps = Integer(Steps),
        validate_every = Integer(ValidateEvery),
        resolution = Integer(Resolution),
        rank = Integer(Rank),
        learning_rate = Number(LearningRate),
        patience = Integer(Patience),
        min_delta = Number(MinDelta),
        precision = Choice(Precision),
    };

    private static int Integer(TextBox input) => int.TryParse(input.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value)
        ? value : throw new InvalidOperationException($"{System.Windows.Automation.AutomationProperties.GetName(input)}에 정수를 입력하세요.");

    private static double Number(TextBox input) => double.TryParse(input.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value)
        && double.IsFinite(value) ? value : throw new InvalidOperationException($"{System.Windows.Automation.AutomationProperties.GetName(input)}에 숫자를 입력하세요.");

    private void ReadSettings(JsonElement settings)
    {
        if (settings.ValueKind != JsonValueKind.Object || !settings.EnumerateObject().Any())
            return;
        Base.Text = Field(settings, "base_model");
        Prompt.Text = Field(settings, "prompt");
        foreach (var (key, input) in new (string, TextBox)[] { ("steps", Steps), ("validate_every", ValidateEvery),
                     ("resolution", Resolution), ("rank", Rank), ("learning_rate", LearningRate), ("patience", Patience), ("min_delta", MinDelta) })
        {
            if (settings.TryGetProperty(key, out var value))
                input.Text = value.ToString();
        }
        Precision.SelectedItem = Precision.Items.OfType<ComboBoxItem>().FirstOrDefault(item => ControlTag(item) == Field(settings, "precision"))
            ?? Precision.Items[0];
    }

    private async void SaveRecipe(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        await Manage("settings", new { values = Recipe() });
        Status.Text = "학습 설정을 저장했습니다.";
    });

    private async void Train(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        if (ControlTag(sender) == "resume")
        {
            await Run(new { kind = "datagen_train", project_path = workspace.ProjectPath,
                resume_model = Required(Models, "이어 학습할 모델을 선택하세요.") });
        }
        else
        {
            if (!Path.IsPathFullyQualified(Base.Text.Trim()) || !File.Exists(Path.Combine(Base.Text.Trim(), "model_index.json")))
                throw new InvalidOperationException("model_index.json이 있는 로컬 Inpainting 가중치 폴더를 선택하세요.");
            await Run(new { kind = "datagen_train", project_path = workspace.ProjectPath,
                dataset_id = Required(Datasets, "먼저 실제 Train·Val의 학습 버전을 고정하세요."), config = Recipe() });
        }
        await Refresh();
        Status.Text = "불량 모델 학습을 마쳤습니다.";
    });

    private void SelectModel(object sender, SelectionChangedEventArgs e)
    {
        if (!setting)
            ShowCheckpoints();
    }

    private void ShowCheckpoints()
    {
        Checkpoints.ItemsSource = Models.SelectedItem is Entry row
            ? row.Value.GetProperty("checkpoints").EnumerateArray().Reverse().Select(item => new Checkpoint(Field(item, "id"),
                Display(item, "step"), Display(item, "epoch"), Display(item, "train_loss"), Display(item, "val_loss"),
                Display(item, "val_defect_loss"), Display(item, "val_background_loss"))).ToArray() : [];
    }

    private async void SelectQuality(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        if (Checkpoints.SelectedItem is not Checkpoint selected)
            throw new InvalidOperationException("품질 검수를 완료한 체크포인트를 선택하세요.");
        await Manage("quality", new { model_id = Required(Models, "학습 모델을 선택하세요."),
            checkpoint = selected.Id, reason = QualityReason.Text.Trim() });
        await Refresh();
        Status.Text = "품질 검수 기준 생성 모델을 저장했습니다.";
    });

    private async void DrawRequested(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        string id = Required(Normals, "바탕으로 쓸 실제 정상 이미지를 선택하세요.");
        var row = await Request("image", ("image_id", id));
        var editor = Editor(row, default, Field(row, "image"), ItemClass.SelectedItem as string ?? "");
        if (editor.ShowDialog() != true)
            return;
        requestedMask = editor.BinaryMask();
        requestedImage = id;
        Status.Text = "생성 요청 영역을 지정했습니다.";
    });

    private async void Generate(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        string id = Required(Normals, "바탕으로 쓸 실제 정상 이미지를 선택하세요.");
        if (requestedMask is null || requestedImage != id)
            throw new InvalidOperationException("현재 이미지 위에 생성할 불량 영역을 그리세요.");
        if (!uint.TryParse(Seed.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out uint seed))
            throw new InvalidOperationException("시드는 0~4294967295 사이의 정수입니다.");
        string allowed = Allowed.Text.Trim();
        if (allowed.Length != 0 && (!Path.IsPathFullyQualified(allowed) || !File.Exists(allowed)))
            throw new InvalidOperationException("허용 영역의 로컬 PNG 파일을 선택하세요.");
        var job = await Run(new { kind = "datagen_generate", project_path = workspace.ProjectPath,
            model_id = Required(GenerateModel, "품질 또는 검증 손실 기준으로 지정된 모델을 선택하세요."),
            image_id = id, requested = requestedMask, allowed, seed, count = ControlTag(sender) == "one" ? 1 : Integer(Count) });
        var samples = job.Output.GetProperty("samples").EnumerateArray().ToArray();
        await Refresh(selectSample: samples.LastOrDefault().ValueKind == JsonValueKind.String ? samples[^1].GetString() : null);
        Tabs.SelectedItem = ReviewTab;
        Status.Text = $"후보 {samples.Length}장을 생성했습니다. 이미지와 정답 마스크를 확인하세요.";
    });

    private async void SelectReview(object sender, SelectionChangedEventArgs e)
    {
        if (!setting)
            await Guard(LoadSelectedSample);
    }

    private async Task LoadSelectedSample()
    {
        string id = Selected(ReviewSamples);
        reviewedMask = null;
        sample = default;
        ReviewOriginal.Source = null;
        ReviewGenerated.Source = null;
        Reason.Text = "";
        if (id.Length == 0)
            return;
        var row = await Request("sample", ("sample_id", id));
        if (Selected(ReviewSamples) != id)
            return;
        sample = row;
        ReviewOriginal.Source = GenerationMaskWindow.ReadImage(Field(sample.GetProperty("paths"), "original"));
        Reason.Text = Field(sample.GetProperty("review"), "reason");
        ShowLayer();
    }

    private void ChangeLayer(object sender, SelectionChangedEventArgs e) => ShowLayer();

    private void ShowLayer()
    {
        if (sample.ValueKind != JsonValueKind.Object)
            return;
        var path = Field(sample.GetProperty("paths"), Choice(Layer));
        ReviewGenerated.Source = path.Length == 0 ? null : GenerationMaskWindow.ReadImage(path);
    }

    private async void EditReview(object sender, RoutedEventArgs e) => await Guard(() =>
    {
        if (sample.ValueKind != JsonValueKind.Object)
            throw new InvalidOperationException("검수할 후보를 선택하세요.");
        var mask = sample.GetProperty("mask");
        var editor = Editor(mask, mask, Field(sample.GetProperty("paths"), "image"), Field(sample, "class_name"));
        if (editor.ShowDialog() == true)
        {
            reviewedMask = editor.BinaryMask();
            Status.Text = "편집한 마스크를 확인했습니다. 승인 또는 미검수를 선택하면 저장합니다.";
        }
        return Task.CompletedTask;
    });

    private async void SaveReview(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        string status = ControlTag(sender);
        var id = Required(ReviewSamples, "검수할 후보를 선택하세요.");
        if (Field(sample, "id") != id)
            throw new InvalidOperationException("후보의 원본과 마스크가 표시될 때까지 기다리세요.");
        if (status == "approved" && reviewedMask is null && Field(sample.GetProperty("review"), "mask").Length == 0)
            throw new InvalidOperationException("먼저 정답 마스크 편집을 열고 불량 위치를 확인하세요.");
        await Manage("review", new { sample_id = id, status, mask = reviewedMask, reason = Reason.Text.Trim() });
        await Refresh(selectSample: id);
        Status.Text = "후보 검수 상태를 저장했습니다.";
    });

    private async void Publish(object sender, RoutedEventArgs e) => await Guard(async () =>
    {
        var ids = ItemRows("samples").Where(row => Field(row.GetProperty("review"), "status") == "approved")
            .Select(row => Field(row, "id")).ToArray();
        if (ids.Length == 0)
            throw new InvalidOperationException("먼저 학습에 사용할 후보와 마스크를 승인하세요.");
        var folder = new OpenFolderDialog();
        if (folder.ShowDialog(this) != true)
            return;
        var row = await Manage("publish", new { sample_ids = ids, output = folder.FolderName });
        resultPath = Field(row, "output");
        Status.Text = $"승인한 {ids.Length}장을 저장했습니다. {resultPath}";
    });

    private Task<JsonElement> Request(string action, params (string Name, object? Value)[] values)
    {
        var request = values.ToDictionary(item => item.Name, item => item.Value);
        request.Add("action", action);
        request.Add("project_path", workspace.ProjectPath);
        return workspace.RequestAsync("learned_generation", request);
    }

    private async Task<JsonElement> Manage(string action, object values)
    {
        var job = await Run(new { kind = "datagen_manage", action, values, project_path = workspace.ProjectPath });
        return job.Output.GetProperty("result");
    }

    private async Task<StudioJobResult> Run(object request)
    {
        running = true;
        Tabs.IsEnabled = false;
        ItemControls.IsEnabled = false;
        try
        {
            return await workspace.RunWorkspaceJobAsync(request, "학습형 불량 생성 작업 중", item =>
            {
                if (Field(item, "event") == "log_message" && item.GetProperty("args").GetArrayLength() > 0)
                    Status.Text = item.GetProperty("args")[0].ToString();
                if (Field(item, "event") == "datagen_checkpoint" && item.GetProperty("args").GetArrayLength() > 0)
                    Status.Text = $"체크포인트 {Display(item.GetProperty("args")[0], "step")} step · 검증 손실 {Display(item.GetProperty("args")[0], "val_loss")}";
                if (Field(item, "event") == "progress_updated" && item.GetProperty("args").GetArrayLength() >= 2)
                    Status.Text = $"진행 {item.GetProperty("args")[0]} / {item.GetProperty("args")[1]}";
            });
        }
        finally
        {
            running = false;
            Tabs.IsEnabled = true;
            ItemControls.IsEnabled = true;
        }
    }

    private async Task Guard(Func<Task> action)
    {
        if (running)
            return;
        try { await action(); }
        catch (Exception error) { Status.Text = error.Message; }
    }

    private async void Cancel(object sender, RoutedEventArgs e)
    {
        if (running)
            await workspace.CancelAsync();
    }

    private void OpenOutput(object sender, RoutedEventArgs e)
    {
        if (Directory.Exists(resultPath))
            Process.Start(new ProcessStartInfo(resultPath) { UseShellExecute = true });
    }

    private void CloseWindow(object sender, RoutedEventArgs e) => Close();

    protected override void OnClosing(CancelEventArgs e)
    {
        e.Cancel = running;
        if (running)
            Status.Text = "진행 중인 작업을 중단하거나 완료한 뒤 닫으세요.";
        base.OnClosing(e);
    }
}
