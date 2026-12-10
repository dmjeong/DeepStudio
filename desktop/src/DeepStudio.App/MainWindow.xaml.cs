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
        DataContext = workspace;
        Dataset.Attach(workspace);
        Review.Attach(workspace);
        Generation.Attach(workspace);
        ModelSettings.Attach(workspace);
        VlmReview.Attach(workspace);
        ModelSettings.CatalogChanged += (_, _) => trainingProject = "";
    }

    private async void Navigate(object sender, SelectionChangedEventArgs e)
    {
        if (ModelsPage is null)
            return;
        FrameworkElement[] pages = [ProjectPage, DatasetHost, TrainPage, InferPage, ExportPage, GenerationHost, ModelsPage, VlmHost];
        for (var index = 0; index < pages.Length; index++)
            pages[index].Visibility = Navigation.SelectedIndex == index ? Visibility.Visible : Visibility.Collapsed;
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
        return ModelSettings.CatalogCount >= 44 && VlmReview.ModelCount >= 2 &&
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
            Dataset.ResetDocument();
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

    private async void OpenRecent(object sender, RoutedEventArgs e)
    {
        try
        {
            var recent = await workspace.RequestAsync("project_recent");
            var paths = recent.GetProperty("paths").EnumerateArray().Select(row => row.GetString()).ToArray();
            if (paths.Length == 0)
            {
                MessageBox.Show(this, "열 수 있는 최근 프로젝트가 없습니다.", "최근 프로젝트");
                return;
            }
            var list = new ListBox { ItemsSource = paths, SelectedIndex = 0 };
            var open = new Button { Content = "열기", IsDefault = true, Margin = new Thickness(0, 8, 0, 0) };
            var content = new DockPanel { Margin = new Thickness(12) };
            DockPanel.SetDock(open, Dock.Bottom);
            content.Children.Add(open);
            content.Children.Add(list);
            var dialog = new Window { Title = "최근 프로젝트", Owner = this, Content = content,
                Width = 620, Height = 330, WindowStartupLocation = WindowStartupLocation.CenterOwner };
            open.Click += (_, _) => { if (list.SelectedItem is string) dialog.DialogResult = true; };
            list.MouseDoubleClick += (_, _) => { if (list.SelectedItem is string) dialog.DialogResult = true; };
            if (dialog.ShowDialog() == true && list.SelectedItem is string path && Dataset.CanLeaveImage())
            {
                Dataset.ResetDocument();
                await workspace.OpenProjectAsync(path);
            }
        }
        catch (Exception error) { MessageBox.Show(this, error.Message, "최근 프로젝트"); }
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
            Dataset.ResetDocument();
            await workspace.CreateProjectAsync(Path.Combine(dialog.FolderName, name), name,
                ProjectClassesInput.Text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                (string)ProjectTaskInput.SelectedValue);
        }
    }

    private async void Train(object sender, RoutedEventArgs e)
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
        if (mode.MissingAsset.Length != 0)
        {
            MessageBox.Show(this, $"선택한 모드의 사전학습 파일이 필요합니다. {mode.MissingAsset}", "학습",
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
        var options = new Dictionary<string, object?>(recipeOverrides)
        {
            ["model_id"] = model.Id, ["training_mode"] = mode.Id, ["epochs"] = epochs, ["batch_size"] = batch, ["input_size"] = size,
            ["in_channels"] = inputChannels, ["device"] = device, ["use_amp"] = device != "cpu" && AmpInput.IsChecked == true,
            ["pretrained_weights"] = mode.RequiresCheckpoint ? CheckpointInput.Text.Trim() : "",
            ["teacher_checkpoint"] = TeacherPanel.Visibility == Visibility.Visible ? TeacherInput.Text.Trim() : "",
            ["original_size_training"] = OriginalSize.IsEnabled && OriginalSize.IsChecked == true,
            ["patch_training"] = PatchTraining.IsEnabled && PatchTraining.IsChecked == true,
        };
        await workspace.TrainModelAsync(model.Name, options);
    }

    internal async Task VerifyReviewAsync(string[] images)
    {
        Navigation.SelectedIndex = 3;
        await Review.RunAsync(images);
        if (Review.VisibleResults != images.Length || !Review.HasComparison)
            throw new InvalidOperationException("배치 추론과 원본 비교를 확인하지 못했습니다.");
        await Review.ArchiveAsync();
    }

    private void OpenExportOptions(object sender, RoutedEventArgs e)
    {
        var options = new ExportOptionsWindow(exportOptions) { Owner = this };
        if (options.ShowDialog() == true)
        {
            exportOptions = options.SelectedOptions;
            string precision = exportOptions.Precision switch { "float16" => "FP16", "int8" => "INT8", _ => "FP32" };
            ExportSummary.Text = $"ONNX · {precision} · opset {exportOptions.Opset} · 출력 검증";
        }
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
        new() { Filter = filter, DefaultExt = suffix, FileName = "model",
            InitialDirectory = Path.Combine(workspace.ProjectDirectory, "exports") };

    private void OpenTrainingHistory(object sender, RoutedEventArgs e) =>
        new TrainingHistoryWindow(workspace) { Owner = this }.ShowDialog();

    private void OpenBenchmark(object sender, RoutedEventArgs e) =>
        new BenchmarkWindow(workspace) { Owner = this }.ShowDialog();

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
