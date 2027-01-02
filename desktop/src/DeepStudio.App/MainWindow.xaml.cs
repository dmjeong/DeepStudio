using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class MainWindow : Window
{
    private readonly Workspace workspace;
    private readonly bool smokeTest;
    private ExportOptions exportOptions = new();

    internal MainWindow(Workspace workspace, bool smokeTest = false)
    {
        this.workspace = workspace;
        this.smokeTest = smokeTest;
        InitializeComponent();
        ProjectTaskInput.ItemsSource = ProjectTasks;
        ProjectTaskInput.SelectedValue = "segment";
        InitializeDisplay();
        DataContext = workspace;
        Dataset.Attach(workspace, !smokeTest);
        Review.Attach(workspace, !smokeTest);
        Generation.Attach(workspace);
        ModelSettings.Attach(workspace);
        ModelSettings.InferenceRequested += path => { Navigation.SelectedIndex = 3; Review.SelectImportedModel(path); };
        // DataGrid handles Enter before the window's bubbling KeyDown handler.
        Review.PreviewKeyDown += PreviewInferenceKey;
        KeyDown += ShellKey;
        VlmReview.Attach(workspace);
        Analysis.Attach(workspace);
        Align.Attach(workspace);
        ModelSettings.CatalogChanged += (_, _) => trainingProject = "";
        workspace.PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(Workspace.Connected) && workspace.Connected)
                _ = RefreshRecentAsync();
        };
        workspace.ProjectLoaded += () =>
        {
            // Reset only after the engine has accepted the new project (including a reopen).
            Dataset.ResetDocument();
            Generation.ResetProject();
            Review.ResetProject();
            trainingProject = "";
            SetExportOptions(new());
            _ = RefreshRecentAsync();
            // This event is raised only after create/open/copy succeeded, including file association opens.
            if (Navigation.SelectedIndex == 1)
                _ = Dataset.ActivateAsync();
            else
                Navigation.SelectedIndex = 1;
        };
    }

    private async void Navigate(object sender, SelectionChangedEventArgs e)
    {
        if (Analysis is null)
            return;
        if (Navigation.SelectedIndex < 0)
        {
            Navigation.SelectedItem = e.RemovedItems.Count > 0 ? e.RemovedItems[0] : Navigation.Items[0];
            return;
        }
        FrameworkElement[] pages = [ProjectPage, DatasetHost, TrainPage, InferPage, ExportPage, GenerationHost, ModelsPage, VlmHost, Analysis, Align];
        for (var index = 0; index < pages.Length; index++)
            pages[index].Visibility = Navigation.SelectedIndex == index ? Visibility.Visible : Visibility.Collapsed;
        if (capturingSmokePage)
            return;
        if (Analysis.Visibility == Visibility.Visible)
            await Analysis.ActivateAsync();
        if (DatasetHost.Visibility == Visibility.Visible)
            await Dataset.ActivateAsync();
        if (InferPage.Visibility == Visibility.Visible)
            Review.Activate();
        if (GenerationHost.Visibility == Visibility.Visible)
            await Generation.ActivateAsync();
        if (ModelsPage.Visibility == Visibility.Visible)
            await ModelSettings.ActivateAsync();
        if (VlmHost.Visibility == Visibility.Visible)
            await VlmReview.ActivateAsync();
        if (TrainPage.Visibility == Visibility.Visible && trainingProject != workspace.ProjectPath)
            await RefreshTrainingFormAsync();
    }

    internal async Task<bool> VerifyAdditionalPagesAsync(string[] images, string model, string key)
    {
        await ModelSettings.ActivateAsync();
        await VlmReview.ActivateAsync();
        return ModelSettings.CatalogCount >= 60 && VlmReview.ModelCount >= 2 &&
            await VlmReview.VerifyPreviewAsync(images[0]) && await Review.VerifyEncryptedAsync(model, key, images);
    }

    internal Task VerifyDatasetBoxesAsync() => Dataset.VerifyBoxesAsync();

    internal async Task VerifyDatasetEditorAsync()
    {
        await Dataset.ActivateAsync();
        if (Navigation.SelectedIndex != 1 || !Dataset.IsVisible || !Dataset.IsManaging)
            throw new InvalidDataException("새 프로젝트에서 데이터 관리 화면이 열리지 않았습니다.");
        Navigation.SelectedIndex = 0;
        foreach (var option in ProjectTasks)
        {
            ProjectTaskInput.SelectedValue = option.Id;
            if (!Equals(ProjectTaskInput.SelectedItem, option))
                throw new InvalidDataException("프로젝트 검사 방법을 선택할 수 없습니다.");
        }
        ProjectTaskInput.SelectedValue = "segment";
        string path = workspace.ProjectPath;
        await workspace.OpenProjectAsync(Path.ChangeExtension(path, ".missing"));
        if (Navigation.SelectedIndex != 0 || workspace.ProjectPath != path)
            throw new InvalidDataException("열기에 실패한 프로젝트로 화면이 전환됐습니다.");
        await workspace.OpenProjectAsync(path);
        await Dataset.ActivateAsync();
        if (Navigation.SelectedIndex != 1 || !Dataset.IsVisible || !Dataset.IsManaging)
            throw new InvalidDataException("프로젝트를 다시 연 뒤 데이터 관리 화면이 열리지 않았습니다.");
        await Dataset.VerifyFilePreviewAsync();
        await CaptureSmokePageAsync(SmokePage.Dataset, "20-dataset-management.png");
        await Dataset.VerifyEditorAsync();
    }

    private async void OpenProject(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog { Filter = "DeepStudio 프로젝트 (*.dvproj)|*.dvproj" };
        if (dialog.ShowDialog(this) == true && Dataset.CanLeaveImage())
        {
            await workspace.OpenProjectAsync(dialog.FileName);
        }
    }

    private async void SaveProject(object sender, RoutedEventArgs e)
    {
        if (Dataset.IsDirty)
            await Dataset.SaveAnnotationAsync();
        if (!Dataset.IsDirty)
            await workspace.SaveProjectAsync();
    }

    private sealed record RecentProject(string Name, string FullPath);
    private int recentRevision;

    private void TrainingAreaResized(object sender, SizeChangedEventArgs e) =>
        Dashboard.LossPlot.Height = Math.Clamp(e.NewSize.Height - 402, 115, 380);

    private void GoToDataset(object sender, RoutedEventArgs e) => Navigation.SelectedIndex = 1;

    private void FollowLog(object sender, TextChangedEventArgs e)
    {
        if (sender is TextBox { IsVisible: true, SelectionLength: 0 } log &&
            log.VerticalOffset + log.ViewportHeight >= log.ExtentHeight - 2)
            log.ScrollToEnd();
    }

    private async void RefreshRecent(object sender, RoutedEventArgs e) => await RefreshRecentAsync();

    private async Task RefreshRecentAsync()
    {
        int revision = ++recentRevision;
        try
        {
            // The Windows screenshot test must never expose a developer's recent paths.
            string[] paths = smokeTest
                ? [workspace.ProjectPath]
                : (await workspace.RequestAsync("project_recent")).GetProperty("paths")
                    .EnumerateArray().Select(row => row.GetString() ?? "").ToArray();
            if (revision != recentRevision)
                return;
            var rows = paths.Where(path => !string.IsNullOrWhiteSpace(path))
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .Select(path => new RecentProject(Path.GetFileNameWithoutExtension(path), path)).ToArray();
            RecentProjects.ItemsSource = rows;
            RecentHint.Text = rows.Length == 0 ? "프로젝트를 만들거나 열면 여기에 표시됩니다." : "";
        }
        catch (Exception error)
        {
            if (revision != recentRevision)
                return;
            RecentProjects.ItemsSource = null;
            RecentHint.Text = $"최근 프로젝트 목록을 가져오지 못했습니다. {error.Message}";
        }
    }

    private async void OpenRecent(object sender, RoutedEventArgs e)
    {
        if (sender is Button { DataContext: RecentProject item } && workspace.CanEdit && Dataset.CanLeaveImage())
            await workspace.OpenProjectAsync(item.FullPath);
    }

    private sealed record TaskOption(string Id, string Title, string English, string Description, string Hint, Wpf.Ui.Controls.SymbolRegular Icon);

    private static readonly TaskOption[] ProjectTasks =
    [
        new("classify", "이미지 분류", "Classification", "사진 전체에 클래스 하나",
            "이미지마다 정상, 파손 등 하나의 클래스를 지정합니다.",
            Wpf.Ui.Controls.SymbolRegular.Tag24),
        new("detect", "객체 탐지", "Object Detection", "대상별 위치와 개수",
            "찾을 대상마다 사각형을 그리고 클래스를 지정합니다.",
            Wpf.Ui.Controls.SymbolRegular.ScanObject24),
        new("segment", "영역 분할", "Segmentation", "결함의 모양과 면적",
            "불량 영역을 픽셀 단위로 칠합니다. 표시하지 않은 영역은 배경으로 학습합니다.",
            Wpf.Ui.Controls.SymbolRegular.DrawShape24),
        new("anomaly", "이상 탐지", "Anomaly Detection", "정상 패턴에서 벗어난 부분",
            "Train에는 정상 이미지, Test에는 정상(good) 및 불량(defect) 이미지를 넣습니다.",
            Wpf.Ui.Controls.SymbolRegular.ImageSearch24),
        new("obb", "회전 상자", "Oriented Bounding Box", "기울어진 대상의 위치와 각도",
            "방향에 맞춰 회전 상자를 그립니다. 현재 회전 상자 프로젝트는 라벨링만 지원합니다.",
            Wpf.Ui.Controls.SymbolRegular.RotateRight24)
    ];

    private void ProjectTaskChanged(object sender, SelectionChangedEventArgs e)
    {
        // A Ctrl-click on a selected ListBox item must not leave task creation without a task.
        if (sender is ListBox { SelectedIndex: -1 } tasks && e.RemovedItems.Count > 0)
            tasks.SelectedItem = e.RemovedItems[0];
    }

    private async void CreateProject(object sender, RoutedEventArgs e)
    {
        if (ProjectTaskInput.SelectedItem is not TaskOption task) return;
        var name = ProjectNameInput.Text.Trim();
        if (string.IsNullOrEmpty(name) || name is "." or ".." || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
        {
            MessageBox.Show(this, "폴더 이름으로 사용할 수 있는 프로젝트 이름을 적어 주세요.", "프로젝트", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        var dialog = new OpenFolderDialog { Title = "프로젝트를 만들 상위 폴더 선택" };
        if (dialog.ShowDialog(this) == true && Dataset.CanLeaveImage())
        {
            await workspace.CreateProjectAsync(Path.Combine(dialog.FolderName, name), name,
                task.Id == "anomaly" ? [] : ProjectClassesInput.Text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                task.Id);
        }
    }

    private async void Train(object sender, RoutedEventArgs e) => await SubmitTrainingAsync();

    internal async Task TrainFromFormForSmokeAsync(int epochs)
    {
        TrainingMode.SelectedValue = "builtin_scratch";
        DeviceInput.SelectedValue = "cpu";
        EpochsInput.Text = epochs.ToString(CultureInfo.InvariantCulture);
        BatchInput.Text = "2";
        SizeInput.Text = "48";
        ChannelInput.SelectedItem = 3;
        OriginalSize.IsChecked = PatchTraining.IsChecked = false;
        if (UnetC2Psa.Visibility != Visibility.Visible)
            throw new InvalidDataException("U-Net Lite에서 C2PSA를 선택할 수 없습니다.");
        UnetC2Psa.IsChecked = true;
        if (NormalizationPanel.Visibility != Visibility.Visible || !NormalizeInput.IsEnabled)
            throw new InvalidDataException("내장 분할에서 입력 정규화 설정을 사용할 수 없습니다.");
        NormalizeInput.SelectedValue = "train";
        if (Dataset.IsDirty || TrainingMode.SelectedValue as string != "builtin_scratch" ||
            ChannelInput.SelectedItem is not 3 || DeviceInput.SelectedValue as string != "cpu")
            throw new InvalidOperationException("학습 폼에서 첫 학습을 시작할 수 없습니다.");
        var keys = AvailableActions().Where(item => item.Shortcut.Length > 0).Select(item => item.Shortcut).ToArray();
        if (keys.Distinct().Count() != keys.Length) throw new InvalidOperationException("중복된 공통 단축키");
        recipeOverrides["layer_debug_enabled"] = true;
        recipeOverrides["layer_debug_patterns"] = "auto";
        recipeOverrides["layer_debug_batches"] = 1;
        var digest = workspace.DatasetDigest;
        await SubmitTrainingAsync(checkOnly: true);
        if (digest != workspace.DatasetDigest || !ProbeStatus.Text.Contains("첫 파라미터 갱신 완료"))
            throw new InvalidOperationException("학습 전 점검이 완료되지 않았습니다. " + ProbeStatus.Text);
        await SubmitTrainingAsync();
        var trace = new TrainingTraceWindow(workspace.ProjectPath, true) { Owner = this };
        await trace.VerifyJournalAsync(epochs);
        if (workspace.Training.Layers.Count == 0)
            throw new InvalidOperationException("기본 분할 모델의 레이어 관찰 결과가 없습니다. " + workspace.Status);
    }

    private async Task SubmitTrainingAsync(bool checkOnly = false)
    {
        if (!int.TryParse(EpochsInput.Text, CultureInfo.InvariantCulture, out var epochs)
            || !int.TryParse(BatchInput.Text, CultureInfo.InvariantCulture, out var batch)
            || !int.TryParse(SizeInput.Text, CultureInfo.InvariantCulture, out var size)
            || DeviceInput.SelectedValue is not string device)
        {
            MessageBox.Show(this, "에폭·배치·입력 크기는 정수로 입력하고 장치를 선택하세요.", "분할 학습",
                MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        if (Dataset.IsDirty)
        {
            MessageBox.Show(this, "편집한 정답을 저장한 뒤 학습을 시작하세요.", "분할 학습",
                MessageBoxButton.OK, MessageBoxImage.Information);
            Navigation.SelectedIndex = 1;
            return;
        }
        if (TrainingModel.SelectedItem is not ModelOption model || TrainingMode.SelectedItem is not ModeOption mode)
        {
            MessageBox.Show(this, "학습 가능한 모델과 모드를 선택하세요.", "학습",
                MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        if (ChannelInput.SelectedItem is not int inputChannels)
            return;
        if (mode.RequiresCheckpoint && !File.Exists(CheckpointInput.Text.Trim()))
        {
            MessageBox.Show(this, "선택한 모드에 사용할 가중치 파일을 지정하세요.", "학습",
                MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        bool patches = PatchTraining.IsEnabled && PatchTraining.IsChecked == true;
        var options = new Dictionary<string, object?>(recipeOverrides)
        {
            ["model_id"] = model.Id, ["training_mode"] = mode.Id, ["epochs"] = epochs, ["batch_size"] = batch, ["input_size"] = size,
            ["in_channels"] = inputChannels, ["device"] = device, ["use_amp"] = device != "cpu" && AmpInput.IsChecked == true,
            ["pretrained_weights"] = mode.RequiresCheckpoint ? CheckpointInput.Text.Trim() : "",
            ["teacher_checkpoint"] = TeacherPanel.Visibility == Visibility.Visible ? TeacherInput.Text.Trim() : "",
            ["original_size_training"] = OriginalSize.IsEnabled && OriginalSize.IsChecked == true,
            ["patch_training"] = patches,
            ["unet_c2psa"] = UnetC2Psa.Visibility == Visibility.Visible && UnetC2Psa.IsChecked == true,
            ["normalization_mode"] = NormalizationPanel.Visibility == Visibility.Visible && NormalizeInput.SelectedValue is "train"
                ? "train" : "imagenet",
            ["layer_debug_per_epoch"] = Enabled(mode.Capabilities, "layer_debug"),
        };
        if (!patches)
            options.Remove("small_object_coverage");
        if (!TryAddTrainingCrop(options) || !await EnsureTrainingWeightsAsync(mode))
            return;
        if (checkOnly)
        {
            await CheckTrainingAsync(model.Name, options);
            return;
        }
        if (await ConfirmTrainingResolutionAsync(model, mode, options))
            await workspace.TrainModelAsync(model.Name, options);
    }

    internal async Task VerifyReviewAsync(string[] images)
    {
        Navigation.SelectedIndex = 3;
        await Review.VerifyLoadedInputsAsync(images);
        await CaptureSmokePageAsync(SmokePage.Inference, "19-loaded-inputs.png");
        await Review.RunLoadedAsync();
        if (Review.VisibleResults != images.Length || !Review.HasComparison)
            throw new InvalidOperationException("배치 추론과 원본 비교를 확인하지 못했습니다.");
        await Review.VerifyTruthNavigationAsync();
        await Review.ArchiveAsync();
    }

    internal async Task VerifyProjectCopyAsync(string destination)
    {
        SetExportOptions(new(Precision: "int8", Validation: workspace.ProjectDirectory,
            Calibration: workspace.ProjectDirectory, Region: [2, 3, 32, 32]));
        if (ExportDialog("ONNX|*.onnx", ".onnx").FileName != "model_int8" || Review.VisibleResults == 0)
            throw new InvalidOperationException("원본 프로젝트의 추론·내보내기 준비 상태가 다릅니다.");
        if (!await workspace.CopyProjectAsync(destination))
            throw new InvalidOperationException(workspace.Status);
        if (exportOptions != new ExportOptions() || !ExportSummary.Text.Contains("FP32") ||
            !Review.HasCleanProject(workspace.CheckpointPath))
            throw new InvalidOperationException("복사본에 원본 프로젝트의 내보내기 설정 또는 추론 결과가 남았습니다.");
    }

    private void OpenExportOptions(object sender, RoutedEventArgs e)
    {
        var options = new ExportOptionsWindow(exportOptions) { Owner = this };
        if (options.ShowDialog() == true)
            SetExportOptions(options.SelectedOptions);
    }

    private void SetExportOptions(ExportOptions options)
    {
        exportOptions = options;
        string precision = options.Precision switch { "float16" => "FP16", "int8" => "INT8", _ => "FP32" };
        ExportSummary.Text = $"ONNX · {precision} · opset {options.Opset} · 출력 검증";
    }

    private async void ExportPlain(object sender, RoutedEventArgs e)
    {
        var dialog = ExportDialog("ONNX (*.onnx)|*.onnx", ".onnx");
        if (dialog.ShowDialog(this) == true)
            await workspace.ExportSegmentationAsync(dialog.FileName, null, exportOptions);
    }

    private async void ExportEncrypted(object sender, RoutedEventArgs e)
    {
        var key = new OpenFileDialog { Filter = "암호 키 (*.key)|*.key", Title = "모델을 암호화할 키 선택" };
        if (key.ShowDialog(this) != true)
            return;
        var output = ExportDialog("암호화 모델 (*.dvsenc)|*.dvsenc", ".dvsenc");
        if (output.ShowDialog(this) == true)
            await workspace.ExportSegmentationAsync(output.FileName, key.FileName, exportOptions);
    }

    private async void CreateKey(object sender, RoutedEventArgs e)
    {
        var key = new SaveFileDialog { Filter = "암호 키 (*.key)|*.key", DefaultExt = ".key", FileName = "model" };
        if (key.ShowDialog(this) == true)
            await workspace.CreateKeyAsync(key.FileName);
    }

    private SaveFileDialog ExportDialog(string filter, string suffix) =>
        new() { Filter = filter, DefaultExt = suffix, FileName = exportOptions.Precision switch
            { "float16" => "model_fp16", "int8" => "model_int8", _ => "model" },
            InitialDirectory = Path.Combine(workspace.ProjectDirectory, "exports") };

    private void OpenTrace(object sender, RoutedEventArgs e)
    {
        if (workspace.ProjectPath.Length == 0) return;
        new TrainingTraceWindow(workspace.ProjectPath, (sender as Button)?.Tag as string == "layers") { Owner = this }.Show();
    }

    private void OpenBenchmark(object sender, RoutedEventArgs e) =>
        new BenchmarkWindow(workspace, exportOptions) { Owner = this }.ShowDialog();

    private async void Cancel(object sender, RoutedEventArgs e) => await workspace.CancelAsync();

    protected override void OnClosing(CancelEventArgs e)
    {
        if (smokeTest)
        {
            base.OnClosing(e);
            return;
        }
        if (!Dataset.CanLeaveImage())
        {
            e.Cancel = true;
            return;
        }
        if (workspace.IsBusy && MessageBox.Show(this, "실행 중인 작업을 중지하고 닫을까요?", "DeepStudio",
                MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes)
            e.Cancel = true;
        base.OnClosing(e);
    }
}
