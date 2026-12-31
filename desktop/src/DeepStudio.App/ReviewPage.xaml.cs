using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ReviewPage : UserControl
{
    private sealed record Region(int Index, string Name);
    private const int DefaultView = -2, RawMask = -1, JudgedView = -3;
    // WPF uses rows as selection keys. Toggling a checkbox must not change
    // equality or hashing, and a new page must never equal the old selection.
    private sealed class Row(int index, string file, string source, string decision, double? score,
                            double? milliseconds, BitmapImage? thumbnail, string findingSummary)
        : System.ComponentModel.INotifyPropertyChanged
    {
        public int Index { get; } = index;
        public string File { get; } = file;
        public string FindingSummary { get; } = findingSummary;
        public string Source { get; } = source;
        public string Decision { get; } = decision;
        public double? Score { get; } = score;
        public double? Milliseconds { get; } = milliseconds;
        public BitmapImage? Thumbnail { get; } = thumbnail;
        public event System.ComponentModel.PropertyChangedEventHandler? PropertyChanged;
        public bool Marked
        {
            get;
            set
            {
                if (field == value) return;
                field = value;
                PropertyChanged?.Invoke(this, new(nameof(Marked)));
            }
        }
    }

    private Workspace? workspace;
    private BitmapSource? originalImage, truthImage;
    private string attachedProject = "", modelPath = "", keyPath = "", cropPath = "", runId = "";
    private CenterCropManifest? authoredCrop;
    private bool archived, populating, openedFromHistory;
    private SegmentRules? overrides, savedRules;
    private string[] segmentClasses = [];
    private string selectedModel = "", resultModel = "";
    private double? anomalyThreshold;
    private bool normalizedScores;
    private int offset, count, pageRevision, imageRevision;
    private const int PerPage = 60;

    private readonly System.Windows.Threading.DispatcherTimer camTimer = new() { Interval = TimeSpan.FromMilliseconds(150) };
    private static string CamPreferences => Path.Combine(Environment.GetFolderPath(
        Environment.SpecialFolder.LocalApplicationData), "DeepVisionStudio", "review-heatmap.json");

    public ReviewPage()
    {
        InitializeComponent();
        InitializeComparison();
        try
        {
            if (File.Exists(CamPreferences) && JsonSerializer.Deserialize<int[]>(File.ReadAllText(CamPreferences))
                is [int opacity, int low, int high] && opacity is >= 0 and <= 100 && 0 <= low && low < high && high <= 100)
                (CamOpacity.Value, CamLow.Value, CamHigh.Value) = (opacity, low, high);
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            System.Diagnostics.Trace.WriteLine(ex.Message);
        }
        foreach (var slider in new[] { CamOpacity, CamLow, CamHigh }) slider.ValueChanged += ChangeCam;
        camTimer.Tick += async (_, _) =>
        {
            camTimer.Stop();
            SaveCamPreferences();
            if (CamControls.IsVisible && Cam.IsChecked == true && GridMode.IsChecked != true)
                await LoadImageAsync(displayOnly: true);
        };
    }

    private void SaveCamPreferences()
    {
        string path = CamPreferences;
        string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(temporary, JsonSerializer.Serialize(new[] { (int)CamOpacity.Value, (int)CamLow.Value, (int)CamHigh.Value }));
            File.Move(temporary, path, true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Note.Text = $"Heatmap 설정을 저장하지 못했습니다. {ex.Message}";
            try { File.Delete(temporary); } catch (Exception cleanup) { System.Diagnostics.Trace.WriteLine(cleanup.Message); }
        }
    }

    private void ChangeCam(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (CamLow.Value >= CamHigh.Value)
        {
            if (sender == CamLow) CamLow.Value = CamHigh.Value - 1;
            else CamHigh.Value = CamLow.Value + 1;
            return;
        }
        // Invalidate pending overlays without detaching either side of the image comparison.
        imageRevision++;
        camTimer.Stop();
        camTimer.Start();
    }

    private void ResetCam(object sender, RoutedEventArgs e) =>
        (CamOpacity.Value, CamLow.Value, CamHigh.Value) = (50, 0, 100);

    // Keep both images in view. Move groups of commands, never the canvases, to a second row.
    private void ReviewPaneResized(object sender, SizeChangedEventArgs e)
    {
        bool compact = e.NewSize.Width < 810;
        foreach (var actions in new[] { ImageActions, FilterActions })
        {
            DockPanel.SetDock(actions, compact ? Dock.Bottom : Dock.Right);
            actions.Margin = compact ? new Thickness(0, 5, 0, 0) : default;
        }
    }

    internal void Attach(Workspace value, bool persistLayout)
    {
        workspace = value;
        _ = new WorkspacePane("inference-model", ModelToggle, ModelPanel, ModelGrip, 242, 400, persistLayout);
        _ = new WorkspacePane("inference-findings", FindingsToggle, FindingsPanel, FindingsGrip, 175, 380, persistLayout);
        _ = new WorkspacePane("inference-input", InputToggle, InputPanel, InputGrip, 168, 360, persistLayout);
    }

    internal void Activate()
    {
        if (workspace is null)
            return;
        if (attachedProject != workspace.ProjectPath)
            ResetProject();
        else if (modelPath.Length == 0 && selectedModel != workspace.CheckpointPath)
            SelectModel("");
    }

    internal void ResetProject()
    {
        attachedProject = workspace?.ProjectPath ?? "";
        modelPath = keyPath = cropPath = "";
        DisplayModel(workspace?.CheckpointPath ?? "");
        authoredCrop = null;
        Full.IsChecked = Cam.IsChecked = TruthToggle.IsChecked = false;
        RefreshCropDescription();
        RulesButton.Visibility = workspace?.DatasetTask is "anomaly" or "segment" ? Visibility.Visible : Visibility.Collapsed;
        SetInputs([]);
        InputStatus.Text = "";
        ClearReview();
    }

    private void ClearReview()
    {
        ResetMarks();
        runId = "";
        archived = openedFromHistory = false;
        overrides = savedRules = null;
        segmentClasses = [];
        resultModel = "";
        anomalyThreshold = null;
        normalizedScores = false;
        resultToInput = [];
        ClearPage();
        Note.Text = "";
        InputStatus.Text = "";
    }

    private void ClearPage()
    {
        pageRevision++;
        reviewFrames.Clear();
        previousResultPosition = -1;
        offset = count = 0;
        PrevPageButton.IsEnabled = NextPageButton.IsEnabled = false;
        ArchiveButton.IsEnabled = runId.Length > 0 && !archived;
        EmptyMessage.Text = runId.Length == 0 ? "모델과 이미지를 선택해 추론하세요." : "결과를 불러오는 중입니다.";
        populating = true;
        try
        {
            Classes.ItemsSource = Decisions.ItemsSource = null;
            Rows.ItemsSource = TileImages.ItemsSource = null;
            Search.Text = "";
            ClearImage();
        }
        finally { populating = false; }
    }

    private void ClearImage(bool keepRegions = false)
    {
        if (camTimer.IsEnabled)
        {
            camTimer.Stop();
            SaveCamPreferences();
        }
        CamControls.Visibility = Visibility.Collapsed;
        imageRevision++;
        ClearComparison();
        ClearFindings();
        originalImage = truthImage = null;
        RefreshSource();
        Result.Source = null;
        Metrics.Text = "";
        if (!keepRegions)
        {
            Regions.ItemsSource = null;
            Regions.Visibility = Visibility.Collapsed;
        }
    }

    private void SelectModel(string path)
    {
        modelPath = path;
        string next = path.Length > 0 ? path : workspace?.CheckpointPath ?? "";
        bool change = !string.Equals(selectedModel, next, StringComparison.OrdinalIgnoreCase);
        DisplayModel(next);
        if (change && inputs.Length != 0)
        {
            SetInputPane(true);
            InputStatus.Text = "모델을 변경했습니다. 같은 이미지로 다시 추론하세요.";
        }
        else UpdateInputActions();
    }

    private void DisplayModel(string path)
    {
        selectedModel = path;
        bool checkpoint = Workspace.IsExportCheckpoint(path);
        Device.IsEnabled = checkpoint;
        DevicePanel.Visibility = checkpoint ? Visibility.Visible : Visibility.Collapsed;
        KeyPanel.Visibility = path.EndsWith(".dvsenc", StringComparison.OrdinalIgnoreCase) ? Visibility.Visible : Visibility.Collapsed;
        DisplayKey();
        bool anomaly = workspace?.DatasetTask == "anomaly";
        Cam.Content = anomaly ? "Heatmap" : "Grad-CAM";
        Cam.Visibility = anomaly || (checkpoint && workspace?.DatasetTask == "classify") ? Visibility.Visible : Visibility.Collapsed;
        if (Cam.Visibility != Visibility.Visible) Cam.IsChecked = false;
        EngineSummary.Text = checkpoint ? "PyTorch · 장치 / 스레드" : "실행기 / CPU 스레드";
        Runtime.IsEnabled = !checkpoint;
        if (checkpoint)
            Runtime.SelectedValue = "auto";
        Model.Text = path.Length == 0 ? "모델 선택" : Path.GetFileName(path);
        Model.ToolTip = path.Length == 0 ? "모델 선택" : path;
    }

    private void UseCheckpoint(object sender, RoutedEventArgs e)
    {
        if (!File.Exists(workspace?.CheckpointPath))
        {
            InputStatus.Text = "이 프로젝트에 저장된 Best 체크포인트가 없습니다.";
            return;
        }
        SelectModel("");
    }

    private void ChooseModel(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Filter = "모델|*.pt;*.pth;*.onnx;*.json;*.dvsenc|모든 파일|*.*" };
        if (picker.ShowDialog(Window.GetWindow(this)) == true)
            SelectModel(picker.FileName);
    }

    private void DisplayKey()
    {
        KeyName.Text = File.Exists(keyPath) ? Path.GetFileName(keyPath) : ".key 파일 필요";
        KeyName.ToolTip = KeyName.Text;
    }

    private void ChooseKey(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Filter = "암호 키 (*.key)|*.key" };
        if (picker.ShowDialog(Window.GetWindow(this)) == true)
        {
            keyPath = picker.FileName;
            DisplayKey();
            InputStatus.Text = "암호 키를 선택했습니다.";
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

    private void Start(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Multiselect = true, Filter = "이미지|*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff" };
        if (picker.ShowDialog(Window.GetWindow(this)) == true)
            StageImages(picker.FileNames);
    }

    private void StartFolder(object sender, RoutedEventArgs e)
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
            StageImages(images);
        }
        catch (Exception error) { InputStatus.Text = error.Message; }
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
            StageImages(images);
        }
        catch (Exception error) { InputStatus.Text = error.Message; }
    }

    private async Task InspectAsync(InputFile[] batch, int[] positions, int focus)
    {
        if (workspace is null || !workspace.CanEdit) return;
        try
        {
            if (attachedProject.Length == 0 || !File.Exists(selectedModel))
                throw new InvalidOperationException("프로젝트와 사용할 모델을 선택하세요.");
            if (!int.TryParse(Threads.Text, CultureInfo.InvariantCulture, out int threads) || threads is < 1 or > 512)
                throw new ArgumentException("CPU 스레드 수는 1~512 사이입니다.");
            bool encrypted = selectedModel.EndsWith(".dvsenc", StringComparison.OrdinalIgnoreCase);
            if (encrypted && !File.Exists(keyPath))
                throw new InvalidOperationException("암호화 모델에 대응하는 키 파일을 선택하세요.");
            var activeModel = selectedModel;
            var activeProject = attachedProject;
            bool reuseRules = !openedFromHistory && string.Equals(activeModel, resultModel, StringComparison.OrdinalIgnoreCase);
            StopInference.Tag = "infer";
            InputStatus.Text = $"검사 중 · {batch.Length:N0}장";
            var job = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "infer", project_path = activeProject, weights = activeModel,
                images = batch.Select(item => item.Path).ToArray(),
                expected_image_hashes = batch.Select(item => item.Hash).ToArray(),
                runtime = Runtime.SelectedValue, threads,
                device = Workspace.IsExportCheckpoint(selectedModel) ? Device.SelectedValue : "cpu",
                gradcam = Cam.IsChecked == true,
                crop_mode = Full.IsChecked == true ? "full" : cropPath.Length > 0 ? "json" : "model", crop_json = cropPath,
                key_path = encrypted ? keyPath : null, capture_masks = true,
                segment_review = overrides is null || !reuseRules
                    ? (object)new { capture_masks = true }
                    : new { min_area = overrides.Area, min_score = overrides.Score, per_class = overrides.Classes, capture_masks = true },
            }, "이미지 추론 중");
            if (activeProject != workspace.ProjectPath || activeProject != attachedProject) return;
            if (!reuseRules)
            {
                overrides = null;
                anomalyThreshold = null;
            }
            savedRules = null;
            segmentClasses = [];
            normalizedScores = false;
            archived = openedFromHistory = false;
            ResetMarks();
            resultModel = activeModel;
            runId = job.Id;
            resultToInput = positions;
            InputStatus.Text = "";
            await ResetReviewAsync(newRun: true, focus: focus);
        }
        catch (Exception error) { InputStatus.Text = error.Message; }
        finally { StopInference.Tag = null; }
    }

    private async void OpenRules(object sender, RoutedEventArgs e)
    {
        if (workspace is null) return;
        if (workspace.IsSegmentationProject)
        {
            if (savedRules is null || runId.Length == 0)
            {
                Note.Text = "먼저 분할 모델로 추론하세요. 결과에 기록된 클래스별로 기준을 조정할 수 있습니다.";
                return;
            }
            var editor = CreateRulesEditor(workspace, overrides ?? savedRules);
            if (editor.ShowDialog() == true)
            {
                overrides = editor.Selected;
                await ResetReviewAsync();
            }
            return;
        }
        var panel = new StackPanel { Margin = new Thickness(14) };
        var threshold = Add(normalizedScores ? "이상검출 임계값 0~1 (비워두면 모델 설정)" : "이상검출 임계값 (비워두면 모델 설정)",
                            anomalyThreshold?.ToString(CultureInfo.InvariantCulture) ?? "");
        var notice = new TextBlock { Margin = new Thickness(0, 6, 0, 6) };
        var ok = new Button { Content = "적용", IsDefault = true };
        panel.Children.Add(notice);
        panel.Children.Add(ok);
        var dialog = new Window { Title = "판정 기준", Owner = Window.GetWindow(this), Content = panel, Width = 400,
            SizeToContent = SizeToContent.Height, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        ok.Click += (_, _) =>
        {
            double parsed = 0;
            if (threshold.Text.Length != 0 &&
                (!double.TryParse(threshold.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out parsed) || !double.IsFinite(parsed)))
            {
                notice.Text = "이상검출 임계값을 숫자로 입력하세요.";
                return;
            }
            if (normalizedScores && parsed is < 0 or > 1)
            {
                notice.Text = "정규화된 이상검출 임계값은 0~1로 입력하세요.";
                return;
            }
            anomalyThreshold = threshold.Text.Length == 0 ? null : parsed;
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

    private SegmentRulesWindow CreateRulesEditor(Workspace active, SegmentRules current) =>
        new(current, segmentClasses,
            (rules, assumeNormal) => active.RequestAsync("inference_zero_alarm", new
            {
                project_path = attachedProject, run_id = runId, saved = archived,
                segment_rules = rules, unlabeled_are_normal = assumeNormal,
            }), !openedFromHistory && string.Equals(resultModel, selectedModel, StringComparison.OrdinalIgnoreCase)
                  ? resultModel : null) { Owner = Window.GetWindow(this) };

    internal async Task VerifyLoadedInputsAsync(string[] images)
    {
        StageImages(images);
        await PreviewInputAsync();
        if (!ShowingInputs || InputPreview.Source is null || !RunAll.IsEnabled ||
            CurrentInput != 0 || inputs.Length != images.Length || runId.Length > 0)
            throw new InvalidDataException($"추론 전 원본 목록을 확인하세요. {PreviewNote.Text}");
        if (images.Length < 2) return;
        var first = InputPreview.Source;
        InputList.SelectedIndex = 1;
        await PreviewInputAsync();
        if (InputPreview.Source is null || ReferenceEquals(first, InputPreview.Source))
            throw new InvalidDataException("원본 목록 두 번째 파일의 미리보기가 다릅니다.");
        InputList.SelectedIndex = 0;
        await PreviewInputAsync();
        if (!ReferenceEquals(first, InputPreview.Source))
            throw new InvalidDataException("원본 목록의 이전 미리보기를 재사용하지 못했습니다.");
    }

    internal async Task<bool> VerifyEncryptedAsync(string model, string key, string[] images)
    {
        Activate();
        // Reopen the PT result as history. No files are selected again below.
        string previousId = runId;
        var restoring = RestoreRunAsync(previousId, true);
        if (inputs.Length == 0 && !restoring.IsCompleted && GridMode.IsEnabled)
            throw new InvalidDataException("목록 복원 중에 보기 전환이 허용됩니다.");
        await restoring;
        if (!GridMode.IsEnabled)
            throw new InvalidDataException("목록을 복원한 후 보기 전환이 비활성화되어 있습니다.");
        if (!inputs.Select(input => input.Path).SequenceEqual(images, StringComparer.OrdinalIgnoreCase) ||
            inputs.Any(input => input.Hash?.Length != 64) || Rows.Items.Count != 2)
            throw new InvalidDataException($"보관한 입력 목록을 복원하지 못했습니다. {Note.Text}");
        SetMark((Row)Rows.Items[1], true);
        SelectImportedModel(model);
        Runtime.SelectedValue = "onnxruntime";
        await PreviewInputAsync();
        if (!ShowingInputs || InputPreview.Source is null || ResultsPane.Visibility == Visibility.Visible ||
            RunMarked.Visibility != Visibility.Visible)
            throw new InvalidDataException("모델 변경 후 입력 또는 선택 항목이 사라졌습니다.");
        await RecheckAsync();
        if (!InputStatus.Text.Contains("키 파일") || runId != previousId || !ShowingInputs)
            throw new InvalidDataException("키 입력 실패 후 검사 원본이 유지되지 않았습니다.");
        keyPath = key;
        DisplayKey();
        if (KeyPanel.Visibility != Visibility.Visible || KeyName.Text != Path.GetFileName(key))
            throw new InvalidDataException("암호화 모델의 키 선택 상태 누락");
        await RunMarkedAsync();
        if (ShowingInputs || VisibleResults != 1 || CurrentInput != 1 || inputs.Length != 2 || !HasComparison)
            throw new InvalidDataException($"체크한 이미지만 다시 추론하지 못했습니다. {InputStatus.Text} {Note.Text}");
        string markedId = runId;
        await RecheckAsync();
        if (runId == markedId || VisibleResults != 1 || CurrentInput != 1 || inputs.Length != 2)
            throw new InvalidDataException($"현재 이미지 재검사에 실패했습니다. {InputStatus.Text} {Note.Text}");
        await RunLoadedAsync();
        if (VisibleResults != images.Length || !HasComparison || archived || CurrentInput != 1 ||
            !string.Equals(model, resultModel, StringComparison.OrdinalIgnoreCase) ||
            !inputs.Select(file => file.Path).SequenceEqual(images, StringComparer.OrdinalIgnoreCase))
            throw new InvalidDataException($"모델 교체 후 전체 원본 재검사에 실패했습니다. {InputStatus.Text} {Note.Text}");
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
            ArchiveButton.IsEnabled = false;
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
            string project = attachedProject;
            var result = await workspace.RequestAsync("inference_runs", new { project_path = project });
            if (project != workspace.ProjectPath || !workspace.CanEdit)
                return;
            var runs = SavedInferenceRun.Read(result);
            if (runs.Length == 0)
            {
                Note.Text = "프로젝트에 보관된 추론 결과가 없습니다.";
                return;
            }
            var list = new ListBox { ItemsSource = runs, DisplayMemberPath = "Label", Margin = new Thickness(12), SelectedIndex = 0 };
            var dialog = new Window { Owner = Window.GetWindow(this), Title = "보관된 추론", Width = 420, Height = 350,
                Content = list, WindowStartupLocation = WindowStartupLocation.CenterOwner };
            list.MouseDoubleClick += (_, _) => { if (list.SelectedItem is SavedInferenceRun) dialog.DialogResult = true; };
            list.KeyDown += (_, e) => { if (e.Key == Key.Enter && list.SelectedItem is SavedInferenceRun) dialog.DialogResult = true; };
            if (dialog.ShowDialog() == true && list.SelectedItem is SavedInferenceRun saved)
            {
                await RestoreRunAsync(saved.Id, true);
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
            await RestoreRunAsync(dialog.InferenceId, false);
        }
        else if (!archived && dialog.DeletedJobs.Contains(runId))
        {
            ClearReview();
            SetInputPane(inputs.Length > 0);
            InputStatus.Text = "작업 기록과 미리보기를 삭제했습니다.";
        }
    }

    private async Task RestoreRunAsync(string id, bool saved)
    {
        SetInputs([]);
        ClearReview();
        openedFromHistory = true;
        archived = saved;
        runId = id;
        await ResetReviewAsync(newRun: true);
    }

    private async Task ResetReviewAsync(bool newRun = false, int focus = 0)
    {
        if (newRun)
        {
            Order.SelectedIndex = 0;
            Descending.IsChecked = false;
            InputStatus.Text = "";
        }
        ClearPage();
        if (newRun) SetInputPane(false);
        await LoadPageAsync(focus / PerPage * PerPage, newRun, focus);
    }

    private void SearchKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key != Key.Enter) return;
        e.Handled = true;
        SearchRows(sender, e);
    }

    private async void SearchRows(object sender, RoutedEventArgs e) => await LoadPageAsync(0);
    private async void ApplyFilters(object sender, SelectionChangedEventArgs e)
    {
        if (!populating) await LoadPageAsync(0);
    }
    private async void Previous(object sender, RoutedEventArgs e) { if (offset > 0) await LoadPageAsync(offset - PerPage); }
    private async void Next(object sender, RoutedEventArgs e) { if (offset + PerPage < count) await LoadPageAsync(offset + PerPage); }

    private async void ChangeView(object sender, RoutedEventArgs e) => await UpdateViewAsync();

    private async Task UpdateViewAsync()
    {
        bool tiles = GridMode.IsChecked == true;
        DetailImages.Visibility = tiles ? Visibility.Collapsed : Visibility.Visible;
        TileImages.Visibility = tiles ? Visibility.Visible : Visibility.Collapsed;
        if (tiles)
        {
            ClearImage();
            await LoadPageAsync();
        }
        else
        {
            pageRevision++;
            await LoadImageAsync();
        }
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

    private void ClearVisibleRows()
    {
        bool wasPopulating = populating;
        populating = true;
        try
        {
            reviewFrames.Clear();
            previousResultPosition = -1;
            ClearImage();
            Rows.SelectedIndex = TileImages.SelectedIndex = -1;
            Rows.ItemsSource = TileImages.ItemsSource = null;
        }
        finally { populating = wasPopulating; }
    }

    private async Task LoadPageAsync(int? requestedOffset = null, bool newRun = false, int focus = 0)
    {
        if (workspace is null || runId.Length == 0)
            return;
        int revision = ++pageRevision;
        int pageOffset = requestedOffset ?? offset;
        try
        {
            var request = PageRequest(pageOffset, includeInputs: newRun);
            ClearVisibleRows();
            // Only the first page carries the input manifest. A view change or filter
            // here would invalidate this request and leave no originals for a rerun.
            JsonElement page;
            if (newRun) Viewport.IsEnabled = false;
            try { page = await workspace.RequestAsync("inference_results", request); }
            finally { if (newRun) Viewport.IsEnabled = true; }
            if (revision != pageRevision)
                return;
            resultModel = Text(page, "result_model");
            if (newRun) ReadRunInputs(page);
            normalizedScores = page.GetProperty("score_normalized").GetBoolean();
            if (page.TryGetProperty("segment_rules", out var rules))
            {
                savedRules = rules.Deserialize<SegmentRules>();
                segmentClasses = page.GetProperty("segment_classes").Deserialize<string[]>() ?? [];
            }
            else savedRules = null;
            populating = true;
            try
            {
                if (Classes.ItemsSource is null)
                {
                    Classes.ItemsSource = new[] { "전체 클래스" }.Concat(page.GetProperty("classes").EnumerateArray().Select(item => item.GetString() ?? "").Where(item => item.Length != 0)).ToArray();
                    Decisions.ItemsSource = new[] { "전체 판정" }.Concat(page.GetProperty("decisions").EnumerateArray().Select(item => item.GetString() ?? "")).ToArray();
                    Classes.SelectedIndex = Decisions.SelectedIndex = 0;
                }
                var rows = page.GetProperty("results").EnumerateArray().Select(row =>
                    new Row(row.GetProperty("index").GetInt32(), Text(row, "filename"), Text(row, "source_class"),
                            Text(row, "decision"), Number(row, "display_score"), Number(row, "elapsed_sec") * 1000,
                            Decode(row, "thumbnail_png"), Text(row, "finding_summary"))).ToArray();
                FindingsColumn.Visibility = rows.Any(row => row.FindingSummary.Length > 0) ? Visibility.Visible : Visibility.Collapsed;
                foreach (var row in rows) row.Marked = marked.Contains(row.Index);
                count = page.GetProperty("filtered_total").GetInt32();
                offset = pageOffset;
                PrevPageButton.IsEnabled = offset > 0;
                NextPageButton.IsEnabled = offset + PerPage < count;
                EmptyMessage.Text = "조건에 맞는 결과가 없습니다.";
                if (rows.Length == 0)
                {
                    // Keep filter choices and rules so clearing the search restores this run.
                    Note.Text = $"0 / {count}장";
                    return;
                }
                Rows.ItemsSource = rows;
                TileImages.ItemsSource = rows;
                Rows.SelectedIndex = Math.Max(0, Array.FindIndex(rows, row => row.Index == focus));
                if (newRun && Rows.SelectedItem is Row chosen) Rows.ScrollIntoView(chosen);
                Note.Text = $"{(count == 0 ? 0 : offset + 1)}–{Math.Min(offset + PerPage, count)} / {count}장";
                if (openedFromHistory)
                    Note.Text += $" · 기록의 모델 {resultModel}";
            }
            finally { populating = false; }
            if (GridMode.IsChecked != true)
                await LoadImageAsync();
        }
        catch (Exception error)
        {
            if (revision != pageRevision) return;
            ClearVisibleRows();
            count = offset = 0;
            PrevPageButton.IsEnabled = NextPageButton.IsEnabled = false;
            EmptyMessage.Text = "결과를 불러오지 못했습니다.";
            Note.Text = error.Message;
        }
    }

    private async void ShowRow(object sender, SelectionChangedEventArgs e)
    {
        UpdateInputActions();
        if (!populating && GridMode.IsChecked != true)
            await LoadImageAsync();
    }
    private async void RefreshImage(object sender, RoutedEventArgs e) => await LoadImageAsync();
    private async void SelectRegion(object sender, SelectionChangedEventArgs e)
    {
        if (!populating && Regions.SelectedItem is Region region)
            await LoadImageAsync(region.Index);
    }

    private object ImageQuery(Row row, int regionId, int[]? detailBox = null, int size = 1200, bool fast = true) => new
    {
        project_path = attachedProject, run_id = runId, saved = archived, index = row.Index, cam = Cam.IsChecked == true,
        cam_opacity = CamOpacity.Value / 100, cam_low = CamLow.Value / 100, cam_high = CamHigh.Value / 100,
        region_id = regionId >= 0 ? regionId : (int?)null, raw_mask = regionId == RawMask,
        segment_rules = overrides, detail_box = detailBox, size, fast_preview = fast && detailBox is null,
    };

    private async Task LoadImageAsync(int regionId = DefaultView, bool displayOnly = false)
    {
        if (!displayOnly)
            ClearImage(keepRegions: regionId != DefaultView);
        int revision = imageRevision;
        if (workspace is null || runId.Length == 0 || Rows.SelectedItem is not Row row)
            return;
        try
        {
            bool Current() => revision == imageRevision && ReferenceEquals(row, Rows.SelectedItem);
            var frame = await GetFrameAsync(row, regionId, Current);
            if (frame is null || !Current()) return;
            if (displayOnly)
            {
                Result.Source = frame.Result;
                SetComparison(row, regionId, frame);
                return;
            }
            CamControls.Visibility = frame.HasCam && Cam.IsChecked == true && regionId == DefaultView
                ? Visibility.Visible : Visibility.Collapsed;
            originalImage = frame.Original;
            truthImage = frame.Truth;
            RefreshSource();
            Result.Source = frame.Result;
            SetComparison(row, regionId, frame);
            ShowFindings(row, frame.Findings);
            if (regionId == DefaultView)
            {
                populating = true;
                try
                {
                    Regions.DisplayMemberPath = "Name";
                    var views = new List<Region>();
                    if (frame.Filtered)
                        views.Add(new Region(JudgedView, $"판정 기준 통과 · {frame.Defects}개"));
                    views.Add(new Region(RawMask, frame.Filtered ? "전체 분할 결과 · 기준 적용 전" : "전체 분할 결과"));
                    Regions.ItemsSource = views.Concat(frame.Regions).ToArray();
                    Regions.SelectedIndex = 0;
                    Regions.Visibility = frame.Filtered || frame.Regions.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
                }
                finally { populating = false; }
                _ = PrefetchResultAsync(revision, Rows.SelectedIndex);
            }
            Metrics.Text = frame.Metrics;
            if (Cam.IsChecked == true && !frame.HasCam && string.IsNullOrEmpty(Metrics.Text))
                Metrics.Text = "저장된 반응 지도가 없습니다. 지원 모델에서 Grad-CAM 또는 Heatmap을 켜고 다시 추론하세요.";
        }
        catch (Exception error) { if (revision == imageRevision) Note.Text = error.Message; }
    }

    internal int VisibleResults => Rows.Items.Count;
    internal bool HasComparison => originalImage is not null && Result.Source is not null;

    internal bool HasCleanProject(string checkpoint) =>
        selectedModel == checkpoint && modelPath == "" && keyPath == "" && runId == "" &&
        inputs.Length == 0 && resultToInput.Length == 0 && InputList.Items.Count == 0 && InputPreview.Source is null &&
        VisibleResults == 0 && marked.Count == 0 && SelectedOnly.IsChecked != true && Classes.Items.Count == 0 && Decisions.Items.Count == 0 &&
        Regions.Items.Count == 0 && Original.Source is null && Result.Source is null;

    internal async Task VerifyTruthNavigationAsync()
    {
        if (truthImage is null || Rows.Items.Count < 2)
            throw new InvalidDataException("정답 비교에 필요한 검증 이미지와 마스크를 확인하세요.");
        int initialCount = count;
        var target = (Row)Rows.Items[1];
        SetMark(target, true);
        SelectedOnly.IsChecked = true;
        await LoadPageAsync(0);
        if (VisibleResults != 1 || Rows.Items[0] is not Row { Marked: true } kept || kept.Index != target.Index)
            throw new InvalidDataException("선택한 행만 보기에서 원본 번호가 달라졌습니다.");
        SelectedOnly.IsChecked = false;
        await LoadPageAsync(0);
        await SelectMatchingAsync();
        if (marked.Count != initialCount)
            throw new InvalidDataException("필터 통과 행이 모두 선택되지 않았습니다.");
        ResetMarks();
        await LoadPageAsync(0);
        if (count != initialCount || Rows.Items.Cast<Row>().Any(item => item.Marked))
            throw new InvalidDataException("선택 해제 후 결과가 복구되지 않았습니다.");
        VerifyComparisonZoom(restoreFit: false);
        TruthToggle.IsChecked = true;
        RefreshSource();
        var first = Original.Source;
        var firstResult = Result.Source;
        populating = true;
        try { Rows.SelectedIndex = 1; }
        finally { populating = false; }
        await LoadImageAsync();
        if (truthImage is null || Original.Source != truthImage || first == Original.Source || manualZoom != 0)
            throw new InvalidDataException("다른 행을 선택한 뒤 정답 보기가 유지되지 않았습니다.");
        var second = Original.Source;
        var secondResult = Result.Source;
        // Real selection events, with no await between rows. A warm pair must
        // appear synchronously, including the ground-truth side of the view.
        Rows.SelectedIndex = 0;
        if (Original.Source != first || Result.Source != firstResult)
            throw new InvalidDataException("캐시된 첫 번째 정답과 결과가 맞지 않습니다.");
        Rows.SelectedIndex = 1;
        if (Original.Source != second || Result.Source != secondResult)
            throw new InvalidDataException("캐시된 두 번째 정답과 결과가 맞지 않습니다.");
        Search.Text = "missing-annotation-9bb7";
        await LoadPageAsync();
        if (VisibleResults != 0 || TileImages.Items.Count != 0 || Original.Source is not null ||
            Result.Source is not null || Regions.Items.Count != 0 || truthImage is not null ||
            originalImage is not null || Note.Text != "0 / 0장")
            throw new InvalidDataException($"검색 후 이전 결과가 남았거나 조회 실패. rows={VisibleResults}, " +
                $"tiles={TileImages.Items.Count}, src={Original.Source is not null}, dst={Result.Source is not null}, " +
                $"regions={Regions.Items.Count}, query={Search.Text}, detail={Note.Text}");
        Search.Text = "";
        TruthToggle.IsChecked = false;
        if (workspace is null || savedRules is null || !segmentClasses.Contains("crack"))
            throw new InvalidDataException("분할 결과에 클래스별 판정 기준이 없습니다.");
        var editor = CreateRulesEditor(workspace, savedRules);
        overrides = editor.VerifyClassEdit("crack");
        editor.Close();
        await LoadPageAsync();
        if (Rows.Items.Count != 2 || Rows.Items.Cast<Row>().Any(row => row.Decision != "OK") ||
            savedRules?.Classes.GetValueOrDefault("crack") != new SegmentLimit(6000, .35))
            throw new InvalidDataException("분할 기준 변경 후 재판정 결과가 일치하지 않습니다.");
        overrides = null;
        await LoadPageAsync();
    }

    private void ToggleTruth(object sender, RoutedEventArgs e) => RefreshSource();

    private void RefreshSource()
    {
        TruthToggle.IsEnabled = truthImage is not null;
        bool truth = truthImage is not null && TruthToggle.IsChecked == true;
        SourceCaption.Text = truth ? "정답" : "원본";
        Original.Source = truth ? truthImage : originalImage;
        SourceDetail.Source = truth ? detailTruth : detailOriginal;
    }

    private static BitmapImage? Decode(JsonElement reply, string key)
    {
        if (!reply.TryGetProperty(key, out var data) || data.ValueKind != JsonValueKind.String) return null;
        // Decode UTF-8 JSON directly without a second, UTF-16 copy of the PNG.
        using var bytes = new MemoryStream(data.GetBytesFromBase64());
        if (bytes.Length == 0) return null;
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
