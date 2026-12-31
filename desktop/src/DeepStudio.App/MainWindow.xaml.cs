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
        InitializeDisplay();
        DataContext = workspace;
        Dataset.Attach(workspace);
        Review.Attach(workspace);
        Generation.Attach(workspace);
        ModelSettings.Attach(workspace);
        ModelSettings.InferenceRequested += path => { Navigation.SelectedIndex = 3; Review.SelectImportedModel(path); };
        // DataGrid handles Enter before the window's bubbling KeyDown handler.
        Review.PreviewKeyDown += PreviewInferenceKey;
        KeyDown += ShellKey;
        VlmReview.Attach(workspace);
        Analysis.Attach(workspace);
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
        FrameworkElement[] pages = [ProjectPage, DatasetHost, TrainPage, InferPage, ExportPage, GenerationHost, ModelsPage, VlmHost, Analysis];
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

    internal Task VerifyDatasetEditorAsync()
    {
        return Dataset.VerifyEditorAsync();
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

    private async void CreateProject(object sender, RoutedEventArgs e)
    {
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
                ProjectClassesInput.Text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                (string)ProjectTaskInput.SelectedValue);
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
        };
        if (!patches)
            options.Remove("small_object_coverage");
        if (!TryAddTrainingCrop(options))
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

    private void OpenModelAnalysis(object sender, RoutedEventArgs e) => Navigation.SelectedItem = AnalysisLink;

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
