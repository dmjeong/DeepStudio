using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ReviewPage : UserControl
{
    private sealed record Region(int Index, string Name);
    private sealed record Row(int Index, string File, string Source, string Decision, double? Score,
                              double? Milliseconds, BitmapImage? Thumbnail);
    private sealed record Saved(string Id, string Time, int Count)
    {
        public string Label => $"{Time} · {Count}장";
    }

    private Workspace? workspace;
    private BitmapImage? originalImage, truthImage;
    private string attachedProject = "", modelPath = "", keyPath = "", cropPath = "", runId = "";
    private CenterCropManifest? authoredCrop;
    private bool archived, populating, rulesEdited;
    private int minArea = 1;
    private double minScore;
    private double? anomalyThreshold;
    private int sam2Grid = 16;
    private double sam2MinScore = 0.5, sam2MaxArea = 10.0;
    private int offset, count, pageRevision, imageRevision;
    private const int PerPage = 60;

    public ReviewPage() => InitializeComponent();

    internal void Attach(Workspace value) => workspace = value;

    internal void Activate()
    {
        if (workspace is null)
            return;
        if (attachedProject != workspace.ProjectPath)
        {
            attachedProject = workspace.ProjectPath;
            modelPath = keyPath = cropPath = runId = "";
            authoredCrop = null;
            Full.IsChecked = false;
            RefreshCropDescription();
            archived = false;
            rulesEdited = false;
            minArea = 1;
            minScore = 0;
            anomalyThreshold = null;
            pageRevision++;
            imageRevision++;
            Rows.ItemsSource = null;
            TileImages.ItemsSource = null;
            originalImage = truthImage = null;
            Original.Source = Result.Source = null;
            RefreshSource();
            Note.Text = Metrics.Text = "";
        }
        Model.Text = modelPath.Length == 0 ? workspace.CheckpointPath : modelPath;
    }

    private void ChooseModel(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Filter = "모델|*.pt;*.onnx;*.json;*.dvsenc|모든 파일|*.*" };
        if (picker.ShowDialog(Window.GetWindow(this)) == true)
            Model.Text = modelPath = picker.FileName;
    }

    private void ChooseKey(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Filter = "암호 키 (*.key)|*.key" };
        if (picker.ShowDialog(Window.GetWindow(this)) == true)
        {
            keyPath = picker.FileName;
            Note.Text = "암호 키를 선택했습니다.";
        }
    }

    private void SelectCrop(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Filter = "크롭 설정|*.json" };
        if (picker.ShowDialog(Window.GetWindow(this)) == true)
        {
            ApplyCrop(picker.FileName, null);
        }
    }

    private void AuthorCrop(object sender, RoutedEventArgs e)
    {
        var dialog = new CenterCropWindow { Owner = Window.GetWindow(this) };
        if (dialog.ShowDialog() == true)
            ApplyCrop(dialog.SavedPath, dialog.SavedCrop);
    }

    private void ApplyCrop(string path, CenterCropManifest? crop)
    {
        cropPath = path;
        authoredCrop = crop;
        Full.IsChecked = false;
        RefreshCropDescription();
    }

    private void UseModelCrop(object sender, RoutedEventArgs e) => ApplyCrop("", null);
    private void CropModeChanged(object sender, RoutedEventArgs e) => RefreshCropDescription();

    private void RefreshCropDescription()
    {
        CropDescription.Text = Full.IsChecked == true ? "판정 영역 · 원본 전체"
            : authoredCrop is CenterCropManifest area ? $"판정 영역 · 중앙 {area.Width:N0}×{area.Height:N0} px · {Path.GetFileName(cropPath)}"
            : cropPath.Length > 0 ? $"판정 영역 · {Path.GetFileName(cropPath)}" : "판정 영역 · 모델 설정";
        CropDescription.ToolTip = cropPath.Length > 0 && Full.IsChecked != true ? cropPath : null;
    }

    private async void Start(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Multiselect = true, Filter = "이미지|*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff" };
        if (picker.ShowDialog(Window.GetWindow(this)) == true)
            await RunAsync(picker.FileNames);
    }

    private async void StartFolder(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFolderDialog { Title = "추론 이미지 폴더 선택" };
        if (picker.ShowDialog(Window.GetWindow(this)) != true)
            return;
        try
        {
            var supported = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { ".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff" };
            var images = Directory.EnumerateFiles(picker.FolderName)
                .Where(path => supported.Contains(Path.GetExtension(path))).OrderBy(path => path, StringComparer.Ordinal).ToArray();
            if (images.Length == 0)
                throw new InvalidOperationException("선택한 폴더에 읽을 이미지가 없습니다.");
            await RunAsync(images);
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private async void StartValidation(object sender, RoutedEventArgs e)
    {
        if (workspace is null || !workspace.CanEdit)
            return;
        try
        {
            string project = workspace.ProjectPath;
            if (project.Length == 0)
                throw new InvalidOperationException("프로젝트를 먼저 여세요.");
            var result = await workspace.RequestAsync("inference_validation_images", new { project_path = project });
            if (workspace.ProjectPath != project)
                return;
            var images = result.GetProperty("images").EnumerateArray().Select(item => item.GetString()!).ToArray();
            if (images.Length == 0)
                throw new InvalidOperationException("검증 데이터에 이미지가 없습니다.");
            await RunAsync(images);
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    internal async Task RunAsync(string[] images)
    {
        if (workspace is null || !workspace.CanEdit)
            return;
        try
        {
            Activate();
            if (attachedProject.Length == 0 || !File.Exists(Model.Text))
                throw new InvalidOperationException("프로젝트와 사용할 모델을 선택하세요.");
            if (!int.TryParse(Threads.Text, CultureInfo.InvariantCulture, out int threads) || threads is < 1 or > 512)
                throw new ArgumentException("CPU 스레드 수는 1~512 사이입니다.");
            bool encrypted = Model.Text.EndsWith(".dvsenc", StringComparison.OrdinalIgnoreCase);
            if (encrypted && !File.Exists(keyPath))
                throw new InvalidOperationException("암호화 모델에 대응하는 키 파일을 선택하세요.");
            var job = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "infer", project_path = attachedProject, weights = Model.Text, images,
                runtime = Runtime.SelectedValue, threads,
                device = Model.Text.EndsWith(".pt", StringComparison.OrdinalIgnoreCase) ? Device.SelectedValue : "cpu",
                gradcam = Cam.IsChecked == true,
                crop_mode = Full.IsChecked == true ? "full" : cropPath.Length > 0 ? "json" : "model", crop_json = cropPath,
                key_path = encrypted ? keyPath : null, capture_masks = true,
                segment_review = new { min_area = minArea, min_score = minScore, capture_masks = true },
                sam2 = new { grid = sam2Grid, min_score = sam2MinScore, max_area_percent = sam2MaxArea },
            }, "이미지 추론 중");
            archived = false;
            runId = job.Id;
            await ResetReviewAsync();
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private async void OpenRules(object sender, RoutedEventArgs e)
    {
        var panel = new StackPanel { Margin = new Thickness(14) };
        var area = Add("분할 최소 면적 (px)", minArea.ToString(CultureInfo.InvariantCulture));
        var score = Add("분할 최소 점수 (0–1)", minScore.ToString(CultureInfo.InvariantCulture));
        var threshold = Add("이상검출 임계값 (비워두면 모델 설정)", anomalyThreshold?.ToString(CultureInfo.InvariantCulture) ?? "");
        var notice = new TextBlock { Margin = new Thickness(0, 6, 0, 6) };
        var ok = new Button { Content = "적용", IsDefault = true };
        panel.Children.Add(notice);
        panel.Children.Add(ok);
        var dialog = new Window { Title = "판정 기준", Owner = Window.GetWindow(this), Content = panel, Width = 400,
            SizeToContent = SizeToContent.Height, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        ok.Click += (_, _) =>
        {
            if (!int.TryParse(area.Text, out int pixels) || pixels < 0 ||
                !double.TryParse(score.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double confidence) ||
                !double.IsFinite(confidence) || confidence is < 0 or > 1)
            {
                notice.Text = "면적은 음이 아닌 정수, 점수는 0–1 사이로 입력하세요.";
                return;
            }
            double parsed = 0;
            if (threshold.Text.Length != 0 &&
                (!double.TryParse(threshold.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out parsed) || !double.IsFinite(parsed)))
            {
                notice.Text = "이상검출 임계값을 숫자로 입력하세요.";
                return;
            }
            minArea = pixels; minScore = confidence; anomalyThreshold = threshold.Text.Length == 0 ? null : parsed;
            rulesEdited = true;
            dialog.DialogResult = true;
        };
        if (dialog.ShowDialog() == true && runId.Length > 0)
            await ResetReviewAsync();

        TextBox Add(string label, string value)
        {
            panel.Children.Add(new TextBlock { Text = label, Margin = new Thickness(0, 6, 0, 0) });
            var box = new TextBox { Text = value };
            panel.Children.Add(box);
            return box;
        }
    }

    private void OpenSam2Settings(object sender, RoutedEventArgs e)
    {
        var panel = new StackPanel { Margin = new Thickness(14) };
        var grid = Add("격자 N×N (1–32)", sam2Grid);
        var score = Add("최소 마스크 점수 (0–1)", sam2MinScore);
        var area = Add("최대 후보 면적 (%)", sam2MaxArea);
        var note = new TextBlock { Margin = new Thickness(0, 6, 0, 6) };
        var apply = new Button { Content = "적용", IsDefault = true };
        panel.Children.Add(note);
        panel.Children.Add(apply);
        var dialog = new Window { Title = "SAM2 체크포인트 자동 분할", Owner = Window.GetWindow(this), Content = panel,
            Width = 390, SizeToContent = SizeToContent.Height, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        apply.Click += (_, _) =>
        {
            if (!int.TryParse(grid.Text, CultureInfo.InvariantCulture, out var n) || n is < 1 or > 32 ||
                !Parse(score, out var minimum) || minimum is < 0 or > 1 ||
                !Parse(area, out var maximum) || maximum is <= 0 or > 100)
            {
                note.Text = "격자 1–32, 점수 0–1, 면적 0 초과 100 이하로 입력하세요.";
                return;
            }
            sam2Grid = n;
            sam2MinScore = minimum;
            sam2MaxArea = maximum;
            dialog.DialogResult = true;
        };
        dialog.ShowDialog();

        TextBox Add(string label, double value)
        {
            panel.Children.Add(new TextBlock { Text = label, Margin = new Thickness(0, 6, 0, 0) });
            var box = new TextBox { Text = value.ToString(CultureInfo.InvariantCulture) };
            panel.Children.Add(box);
            return box;
        }

        static bool Parse(TextBox box, out double value) =>
            double.TryParse(box.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out value) && double.IsFinite(value);
    }

    internal async Task<bool> VerifyEncryptedAsync(string model, string key, string[] images)
    {
        Activate();
        modelPath = model;
        keyPath = key;
        Runtime.SelectedValue = "onnxruntime";
        await RunAsync(images);
        if (VisibleResults != images.Length || !HasComparison || archived)
            return false;
        await ArchiveAsync();
        return archived;
    }

    private async void Stop(object sender, RoutedEventArgs e)
    {
        if (workspace is not null) await workspace.CancelAsync();
    }

    private async void Archive(object sender, RoutedEventArgs e) => await ArchiveAsync();

    internal async Task ArchiveAsync()
    {
        if (workspace is null || runId.Length == 0 || archived)
            return;
        try
        {
            await workspace.RunWorkspaceJobAsync(new
            {
                kind = "inference_archive", project_path = attachedProject, job_id = runId,
            }, "추론 결과를 프로젝트에 보관 중");
            archived = true;
            Note.Text = "결과를 프로젝트에 보관했습니다.";
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private async void OpenRuns(object sender, RoutedEventArgs e)
    {
        if (workspace is null || attachedProject.Length == 0)
            return;
        try
        {
            var result = await workspace.RequestAsync("inference_runs", new { project_path = attachedProject });
            var runs = result.GetProperty("runs").EnumerateArray().Select(row =>
                new Saved(Text(row, "id"), Text(row, "finished_at"), row.GetProperty("output").GetProperty("completed").GetInt32())).ToArray();
            var list = new ListBox { ItemsSource = runs, DisplayMemberPath = "Label", Margin = new Thickness(12), SelectedIndex = 0 };
            var dialog = new Window { Owner = Window.GetWindow(this), Title = "보관된 추론", Width = 420, Height = 350,
                Content = list, WindowStartupLocation = WindowStartupLocation.CenterOwner };
            list.MouseDoubleClick += (_, _) => { if (list.SelectedItem is Saved) dialog.DialogResult = true; };
            list.KeyDown += (_, e) => { if (e.Key == System.Windows.Input.Key.Enter && list.SelectedItem is Saved) dialog.DialogResult = true; };
            if (dialog.ShowDialog() == true && list.SelectedItem is Saved saved)
            {
                archived = true;
                runId = saved.Id;
                await ResetReviewAsync();
            }
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private void CompareRuns(object sender, RoutedEventArgs e)
    {
        if (workspace is not null && attachedProject.Length > 0)
            new InferenceCompareWindow(workspace, attachedProject) { Owner = Window.GetWindow(this) }.ShowDialog();
    }

    private async void OpenJobs(object sender, RoutedEventArgs e)
    {
        if (workspace is null)
            return;
        var dialog = new JobStorageWindow(workspace, attachedProject) { Owner = Window.GetWindow(this) };
        dialog.ShowDialog();
        if (dialog.InferenceId.Length > 0)
        {
            archived = false;
            runId = dialog.InferenceId;
            await ResetReviewAsync();
        }
        else if (!archived && dialog.DeletedJobs.Contains(runId))
        {
            runId = "";
            pageRevision++;
            imageRevision++;
            Rows.ItemsSource = TileImages.ItemsSource = null;
            originalImage = truthImage = null;
            RefreshSource();
            Result.Source = null;
            Note.Text = "작업 기록과 미리보기를 삭제했습니다.";
            Metrics.Text = "";
            Regions.Visibility = Visibility.Collapsed;
        }
    }

    private async Task ResetReviewAsync()
    {
        populating = true;
        try { Classes.ItemsSource = Decisions.ItemsSource = null; Search.Text = ""; }
        finally { populating = false; }
        offset = 0;
        await LoadPageAsync();
    }

    private async void SearchRows(object sender, RoutedEventArgs e) { offset = 0; await LoadPageAsync(); }
    private async void ApplyFilters(object sender, SelectionChangedEventArgs e)
    {
        if (!populating) { offset = 0; await LoadPageAsync(); }
    }
    private async void Previous(object sender, RoutedEventArgs e) { if (offset > 0) { offset -= PerPage; await LoadPageAsync(); } }
    private async void Next(object sender, RoutedEventArgs e) { if (offset + PerPage < count) { offset += PerPage; await LoadPageAsync(); } }

    private async void ChangeView(object sender, RoutedEventArgs e) => await UpdateViewAsync();

    private async Task UpdateViewAsync()
    {
        bool tiles = GridMode.IsChecked == true;
        DetailImages.Visibility = tiles ? Visibility.Collapsed : Visibility.Visible;
        TileImages.Visibility = tiles ? Visibility.Visible : Visibility.Collapsed;
        if (tiles)
            await LoadPageAsync();
        else
            await LoadImageAsync();
    }

    private async void OpenTile(object sender, SelectionChangedEventArgs e)
    {
        if (populating || TileImages.SelectedItem is not Row row)
            return;
        populating = true;
        Rows.SelectedItem = row;
        TileImages.SelectedIndex = -1;
        populating = false;
        GridMode.IsChecked = false;
        await UpdateViewAsync();
    }

    private async Task LoadPageAsync()
    {
        if (workspace is null || runId.Length == 0)
            return;
        int revision = ++pageRevision;
        try
        {
            var page = await workspace.RequestAsync("inference_results", new
            {
                project_path = attachedProject, run_id = runId, saved = archived, offset, limit = PerPage, search = Search.Text,
                class_name = Classes.SelectedIndex > 0 ? Classes.SelectedItem : "", decision = Decisions.SelectedIndex > 0 ? Decisions.SelectedItem : "",
                threshold = anomalyThreshold, sort = Order.SelectedValue, descending = Descending.IsChecked == true,
                segment_rules = rulesEdited ? new { min_area = minArea, min_score = minScore } : null,
                thumbnails = GridMode.IsChecked == true,
            });
            if (revision != pageRevision)
                return;
            populating = true;
            try
            {
                if (Classes.ItemsSource is null)
                {
                    Classes.ItemsSource = new[] { "전체 클래스" }.Concat(page.GetProperty("classes").EnumerateArray().Select(item => item.GetString() ?? "").Where(item => item.Length != 0)).ToArray();
                    Decisions.ItemsSource = new[] { "전체 판정" }.Concat(page.GetProperty("decisions").EnumerateArray().Select(item => item.GetString() ?? "")).ToArray();
                    Classes.SelectedIndex = Decisions.SelectedIndex = 0;
                }
                count = page.GetProperty("filtered_total").GetInt32();
                var rows = page.GetProperty("results").EnumerateArray().Select(row =>
                    new Row(row.GetProperty("index").GetInt32(), Text(row, "filename"), Text(row, "source_class"),
                            Text(row, "decision"), Number(row, "display_score"), Number(row, "elapsed_sec") * 1000,
                            Decode(Text(row, "thumbnail_png")))).ToArray();
                Rows.ItemsSource = rows;
                TileImages.ItemsSource = rows;
                Rows.SelectedIndex = 0;
                Note.Text = $"{(count == 0 ? 0 : offset + 1)}–{Math.Min(offset + PerPage, count)} / {count}장";
            }
            finally { populating = false; }
            if (GridMode.IsChecked != true)
                await LoadImageAsync();
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private async void ShowRow(object sender, SelectionChangedEventArgs e)
    {
        if (!populating && GridMode.IsChecked != true)
            await LoadImageAsync();
    }
    private async void RefreshImage(object sender, RoutedEventArgs e) => await LoadImageAsync();
    private async void SelectRegion(object sender, SelectionChangedEventArgs e)
    {
        if (!populating && Regions.SelectedItem is Region region)
            await LoadImageAsync(region.Index);
    }

    private async Task LoadImageAsync(int regionId = -2)
    {
        int revision = ++imageRevision;
        originalImage = truthImage = null;
        RefreshSource();
        Result.Source = null;
        Metrics.Text = "";
        if (workspace is null || runId.Length == 0 || Rows.SelectedItem is not Row row)
            return;
        try
        {
            var image = await workspace.RequestAsync("inference_image", new
            {
                project_path = attachedProject, run_id = runId, saved = archived, index = row.Index, cam = Cam.IsChecked == true,
                region_id = regionId >= 0 ? regionId : (int?)null,
            });
            if (revision != imageRevision)
                return;
            originalImage = Decode(Text(image, "original_png"));
            truthImage = Decode(Text(image, "ground_truth_png"));
            RefreshSource();
            Result.Source = Decode(Text(image, "result_png"));
            if (regionId == -2)
            {
                populating = true;
                try
                {
                    var regions = image.GetProperty("regions").EnumerateArray()
                        .Select((item, index) => new Region(index, $"{Text(item, "name")} · {item.GetProperty("area_px").GetInt32():N0} px")).ToArray();
                    Regions.DisplayMemberPath = "Name";
                    Regions.ItemsSource = new[] { new Region(-1, "전체 분할 결과") }.Concat(regions).ToArray();
                    Regions.SelectedIndex = 0;
                    Regions.Visibility = regions.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
                }
                finally { populating = false; }
            }
            var evaluation = image.GetProperty("evaluation");
            Metrics.Text = evaluation.ValueKind == JsonValueKind.Object && evaluation.TryGetProperty("per_class", out var classes)
                ? string.Join("  ·  ", classes.EnumerateArray().Select(item => $"{Text(item, "name")} IoU {Number(item, "iou"):P1}"))
                : evaluation.ValueKind == JsonValueKind.Object ? Text(evaluation, "reason") : Text(image, "error");
        }
        catch (Exception error) { if (revision == imageRevision) Note.Text = error.Message; }
    }

    internal int VisibleResults => Rows.Items.Count;
    internal bool HasComparison => originalImage is not null && Result.Source is not null;

    private void ToggleTruth(object sender, RoutedEventArgs e) => RefreshSource();

    private void RefreshSource()
    {
        TruthToggle.IsEnabled = truthImage is not null;
        if (truthImage is null)
            TruthToggle.IsChecked = false;
        bool truth = TruthToggle.IsChecked == true;
        SourceCaption.Text = truth ? "정답" : "원본";
        Original.Source = truth ? truthImage : originalImage;
    }

    private static BitmapImage? Decode(string data)
    {
        if (data.Length == 0) return null;
        using var bytes = new MemoryStream(Convert.FromBase64String(data));
        var image = new BitmapImage();
        image.BeginInit();
        image.CacheOption = BitmapCacheOption.OnLoad;
        image.StreamSource = bytes;
        image.EndInit();
        image.Freeze();
        return image;
    }

    private static double? Number(JsonElement row, string key) => row.TryGetProperty(key, out var value) &&
        value.ValueKind == JsonValueKind.Number ? value.GetDouble() : null;
    private static string Text(JsonElement row, string key) => row.TryGetProperty(key, out var value) &&
        value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";
}
