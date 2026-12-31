using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace DeepStudio.App;

public sealed class VlmPathCaption : IValueConverter
{
    public object Convert(object value, Type targetType, object parameter, CultureInfo culture)
    {
        if (value is not string path || !Path.IsPathFullyQualified(path))
            return value;
        var leaf = Path.GetFileName(Path.TrimEndingDirectorySeparator(path));
        return leaf.Length == 0 ? path : leaf;
    }

    public object ConvertBack(object value, Type targetType, object parameter, CultureInfo culture) =>
        throw new NotSupportedException();
}

public partial class VlmPage : UserControl
{
    private sealed record VlmModel(string Id, string Name, string Architecture, string Repository, int DefaultBudget,
        int[] Budgets, string Adapter);
    private sealed record BudgetOption(int Value, string Name);
    private sealed record ComparisonRow(string Name, string Accuracy, string Missed, string FalseReject,
        string Abstain, string P50, string P95, string Status);

    private Workspace? workspace;
    private string? knownProject;
    private bool loading;
    private bool running;
    private bool receivedPrediction;
    private string currentPath = "";
    private string resultFolder = "";
    private int imageWidth;
    private int imageHeight;
    private Rect previewBounds = Rect.Empty;
    private double previewPixelsPerUnit;
    private int previewRequest;
    private Task? pendingPreview;
    private bool waitingForPreview;
    private Point? roiStart;
    private Point? roiEnd;

    public VlmPage()
    {
        InitializeComponent();
        ImageFrame.LayoutUpdated += (_, _) =>
        {
            if (ImageFrame.IsVisible && Preview.Source is not null &&
                Math.Abs(PreviewDeviceScale() - previewPixelsPerUnit) > 1e-6)
                ArrangePreview();
        };
        foreach (var input in new[] { Classes, ReferencePath, BasePath, DataPath, OutputPath })
            input.TextChanged += ReviewSettingsChanged;
        Budget.SelectionChanged += ReviewSettingsChanged;
        Bits.SelectionChanged += ReviewSettingsChanged;
        Explain.Checked += ReviewSettingsChanged;
        Explain.Unchecked += ReviewSettingsChanged;
        Downloads.Checked += ReviewSettingsChanged;
        Downloads.Unchecked += ReviewSettingsChanged;
        Modes.SelectedItem = InspectMode;
        ResetPreview();
    }

    private void ReviewSettingsChanged(object sender, RoutedEventArgs e) => ResetPrediction();

    private void SelectSetup(object sender, RoutedEventArgs e) => Modes.SelectedItem = SetupMode;

    private void ModeChanged(object sender, SelectionChangedEventArgs e)
    {
        if (Results is null)
            return;
        if (Modes.SelectedItem is null)
        {
            // Ctrl-click can deselect the current item in a single-select ListBox.
            Modes.SelectedItem = e.RemovedItems.Count > 0 ? e.RemovedItems[0] : InspectMode;
            return;
        }
        static Visibility Show(bool active) => active ? Visibility.Visible : Visibility.Collapsed;
        bool inspect = InspectMode.IsSelected, train = TrainMode.IsSelected;
        ReviewStart.Visibility = Explain.Visibility = Show(inspect);
        TrainActions.Visibility = EpochPanel.Visibility = Show(train);
        CompareStart.Visibility = ComparisonSettings.Visibility = Show(CompareMode.IsSelected);
        SetupStart.Visibility = SetupSettings.Visibility = Show(SetupMode.IsSelected);
        ModelSettings.Visibility = WeightsSettings.Visibility = Show(inspect || train);
        Folders.Visibility = Show(!SetupMode.IsSelected);
        Folders.IsExpanded = train || CompareMode.IsSelected;
        ClassTitle.Text = train ? "시험 클래스" : "검사 클래스";
        UpdateAdapterFields();
        SettingsScroll.ScrollToHome();
        Results.SelectedItem = inspect ? ResultTab : CompareMode.IsSelected ? ComparisonTab : LogTab;
    }

    private void AdapterChanged(object sender, TextChangedEventArgs e)
    {
        UpdateAdapterFields();
        ResetPrediction();
    }

    private void UpdateAdapterFields()
    {
        bool adapter = !string.IsNullOrWhiteSpace(AdapterPath.Text);
        AdapterHint.Visibility = adapter ? Visibility.Visible : Visibility.Collapsed;
        // Training always uses the original weights. A trained adapter supplies
        // its own vocabulary, reference and budget during inference only.
        bool usePreset = InspectMode.IsSelected && adapter;
        ClassSettings.Visibility = SetupMode.IsSelected || usePreset ? Visibility.Collapsed : Visibility.Visible;
        ReferenceSettings.Visibility = ClassSettings.Visibility;
        Budget.IsEnabled = !usePreset;
        if (TrainMode.IsSelected && adapter)
            ClassSettings.Visibility = Visibility.Collapsed;
    }

    internal void Attach(Workspace context) => workspace = context;

    internal async Task ActivateAsync()
    {
        if (workspace?.Connected != true || loading || running || knownProject == workspace.ProjectPath)
            return;
        string location = workspace.ProjectPath;
        loading = true;
        try
        {
            var result = await workspace.RequestAsync("vlm_settings", new { project_path = location });
            if (location != workspace.ProjectPath)
                return;
            DataPath.Text = Field(result, "data");
            OutputPath.Text = Field(result, "output");
            Classes.Text = string.Join(", ", result.GetProperty("classes").EnumerateArray().Select(item => item.GetString()));
            Binary.Text = Field(result, "llama_server");
            ImagePath.Clear();
            ResetPreview();
            BasePath.Clear();
            ReferencePath.Clear();
            Label.Clear();
            NormalClass.Clear();
            Modes.SelectedItem = InspectMode;
            Results.SelectedItem = ResultTab;
            SetResult("");
            Log.Clear();
            ComparisonRows.ItemsSource = null;
            var models = result.GetProperty("models").EnumerateArray().Select(item => new VlmModel(
                Field(item, "id"), Field(item, "title"), Field(item, "architecture"), Field(item, "repository"),
                item.GetProperty("default_budget").GetInt32(), item.GetProperty("budgets").EnumerateArray()
                    .Select(value => value.GetInt32()).ToArray(), Field(item, "adapter"))).ToArray();
            Model.ItemsSource = models;
            Model.SelectedItem = models.FirstOrDefault(item => item.Id == Field(result, "default_model"));
            RuntimeState.Content = result.GetProperty("runtime_present").GetBoolean()
                ? "실행 파일 확인됨" : "환경 준비 필요";
            Message.Text = "";
            knownProject = location;
        }
        catch (Exception error)
        {
            Message.Text = error.Message;
        }
        finally
        {
            loading = false;
        }
    }

    private void ChangeModel(object sender, SelectionChangedEventArgs e)
    {
        if (Model.SelectedItem is not VlmModel model)
            return;
        Budget.ItemsSource = model.Budgets.Select(value => new BudgetOption(value,
            model.Architecture == "gemma4" ? $"{value} 토큰" : $"긴 변 {value} px")).ToArray();
        Budget.SelectedItem = ((BudgetOption[])Budget.ItemsSource).FirstOrDefault(item => item.Value == model.DefaultBudget);
        AdapterPath.Text = model.Adapter;
        BasePath.Clear();
        BasePath.Tag = model.Repository;
        ResetPrediction();
    }

    private void BrowseFolder(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: string name } || FindName(name) is not TextBox input)
            return;
        var dialog = new OpenFolderDialog();
        if (Directory.Exists(input.Text))
            dialog.InitialDirectory = input.Text;
        if (dialog.ShowDialog(Window.GetWindow(this)) == true)
            input.Text = dialog.FolderName;
    }

    private async void BrowseFile(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: string name } || FindName(name) is not TextBox input)
            return;
        var dialog = new OpenFileDialog
        {
            Filter = name is "SetupPython" or "Binary"
                ? "실행 파일 (*.exe)|*.exe"
                : "이미지 (*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff;*.webp)|*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff;*.webp",
        };
        if (dialog.ShowDialog(Window.GetWindow(this)) == true)
        {
            input.Text = dialog.FileName;
            if (name == "ImagePath")
                await LoadPreviewAsync();
        }
    }

    private async void ImagePathChanged(object sender, RoutedEventArgs e) => await LoadPreviewAsync();

    private async void ImageKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key != Key.Enter)
            return;
        e.Handled = true;
        await LoadPreviewAsync();
    }

    private static string? DroppedFile(DragEventArgs e) =>
        e.Data.GetData(DataFormats.FileDrop) is string[] { Length: 1 } paths ? paths[0] : null;

    private void ImageDragOver(object sender, DragEventArgs e)
    {
        e.Effects = !running && !loading && DroppedFile(e) != null ? DragDropEffects.Copy : DragDropEffects.None;
        e.Handled = true;
    }

    private async void DropImage(object sender, DragEventArgs e)
    {
        e.Handled = true;
        if (loading || running || DroppedFile(e) is not string path)
            return;
        ImagePath.Text = path;
        await LoadPreviewAsync();
    }

    private void ImageEdited(object sender, TextChangedEventArgs e)
    {
        if (ImagePath.Text.Trim() == currentPath && currentPath.Length > 0)
            return;
        // Comparison uses the same coordinates across a test folder, even without a preview.
        ResetPreview(clearRegion: !CompareMode.IsSelected);
        Message.Text = "";
    }

    private void ResetPreview(bool clearRegion = true)
    {
        ++previewRequest;
        pendingPreview = null;
        currentPath = "";
        Preview.Source = null;
        previewBounds = Rect.Empty;
        previewPixelsPerUnit = 0;
        imageWidth = imageHeight = 0;
        Dimensions.Text = PreviewScale.Text = "";
        PreviewInfo.Visibility = Visibility.Collapsed;
        ImageHint.Text = "‘이미지 열기’를 누르거나 여기에 이미지 한 장을 놓으세요.";
        EmptyImage.Visibility = Visibility.Visible;
        SampleEditor.IsEnabled = false;
        if (clearRegion)
            Roi.Clear();
        DrawRoi();
        ResetPrediction();
    }

    private void ResetPrediction()
    {
        if (receivedPrediction && InspectMode.IsSelected && !running)
            Message.Text = "";
        receivedPrediction = false;
        Prediction.Text = Preview.Source is null ? "검사할 이미지를 선택하세요." : "검사 대기 중";
        Observation.Text = Preview.Source is null
            ? "검사를 마치면 예측 클래스와 선택한 관찰 설명이 표시됩니다."
            : "‘한 장 검사’를 누르면 선택한 영역의 클래스를 예측합니다.";
    }

    private Task LoadPreviewAsync()
    {
        string path = ImagePath.Text.Trim();
        if (workspace?.Connected != true || running || path == currentPath || path.Length == 0)
            return Task.CompletedTask;
        // Focus loss, Enter and the review button can all request the same path.
        // Editing the path invalidates both the cached task and its request number.
        if (pendingPreview is { IsCompleted: false })
            return pendingPreview;
        return pendingPreview = FetchPreviewAsync(workspace, path, ++previewRequest);
    }

    private async Task FetchPreviewAsync(Workspace context, string path, int request)
    {
        ImageHint.Text = "이미지를 불러오는 중입니다.";
        try
        {
            var reply = await context.RequestAsync("vlm_preview", new { image = path });
            if (request != previewRequest || path != ImagePath.Text.Trim())
                return;
            var bitmap = await Task.Run(() => DecodePreview(reply));
            if (request != previewRequest || path != ImagePath.Text.Trim())
                return;
            Preview.Source = bitmap;
            imageWidth = reply.GetProperty("width").GetInt32();
            imageHeight = reply.GetProperty("height").GetInt32();
            currentPath = path;
            Dimensions.Text = $"{imageWidth} × {imageHeight} px";
            PreviewInfo.Visibility = Visibility.Visible;
            EmptyImage.Visibility = Visibility.Collapsed;
            SampleEditor.IsEnabled = !running;
            if (!running)
                Message.Text = "";
            // A region may have been entered while the preview was loading.
            ArrangePreview();
            ResetPrediction();
        }
        catch (Exception error)
        {
            if (request != previewRequest)
                return;
            ResetPreview(clearRegion: false);
            ImageHint.Text = "이미지를 열 수 없습니다. 경로와 파일 형식을 확인하세요.";
            if (!running)
                Message.Text = error.Message;
        }
    }

    private static BitmapImage DecodePreview(JsonElement reply)
    {
        using var bytes = new MemoryStream(reply.GetProperty("preview_base64").GetBytesFromBase64(), writable: false);
        var bitmap = new BitmapImage();
        bitmap.BeginInit();
        bitmap.CacheOption = BitmapCacheOption.OnLoad;
        bitmap.StreamSource = bytes;
        bitmap.EndInit();
        bitmap.Freeze();
        return bitmap;
    }

    private async Task<bool> PrepareReviewAsync()
    {
        if (waitingForPreview || workspace?.CanEdit != true || running || loading || !InspectMode.IsSelected)
            return false;
        string path = ImagePath.Text.Trim();
        if (path.Length == 0)
        {
            Message.Text = "검사할 이미지를 선택하세요.";
            return false;
        }
        string project = workspace.ProjectPath;
        waitingForPreview = true;
        ReviewStart.IsEnabled = false;
        try
        {
            var preview = LoadPreviewAsync();
            int request = previewRequest;
            await preview;
            return request == previewRequest && path == currentPath && path == ImagePath.Text.Trim() &&
                Preview.Source is not null && InspectMode.IsSelected && !running && !loading &&
                workspace.CanEdit && project == workspace.ProjectPath;
        }
        finally
        {
            waitingForPreview = false;
            ReviewStart.IsEnabled = true;
        }
    }

    private double PreviewDeviceScale()
    {
        double dpi = VisualTreeHelper.GetDpi(ImageFrame).DpiScaleX;
        if (PresentationSource.FromVisual(ImageFrame)?.RootVisual is not Visual root) return dpi;
        double scale = ImageFrame.TransformToAncestor(root).TransformBounds(new Rect(0, 0, 1, 1)).Width;
        return scale > 0 && double.IsFinite(scale) ? dpi * scale : dpi;
    }

    private void ArrangePreview()
    {
        if (Preview.Source is not BitmapSource bitmap || imageWidth <= 0 || imageHeight <= 0 ||
            ImageFrame.ActualWidth <= 0 || ImageFrame.ActualHeight <= 0)
        {
            previewBounds = Rect.Empty;
            DrawRoi();
            return;
        }
        previewPixelsPerUnit = PreviewDeviceScale();
        bool original = bitmap.PixelWidth == imageWidth && bitmap.PixelHeight == imageHeight;
        double fit = Math.Min(ImageFrame.ActualWidth / imageWidth, ImageFrame.ActualHeight / imageHeight);
        // Small sources can be viewed at up to 2x. Never magnify a reduced preview beyond its own resolution.
        double limit = original ? 2 : Math.Min((double)bitmap.PixelWidth / imageWidth, (double)bitmap.PixelHeight / imageHeight);
        double zoom = Math.Min(fit * previewPixelsPerUnit, limit);
        double scale = zoom / previewPixelsPerUnit;
        double width = imageWidth * scale, height = imageHeight * scale;
        // Use a single original-aspect rectangle for rendering, hit testing and ROI projection.
        // A rounded thumbnail's aspect ratio can differ slightly from the source.
        previewBounds = new((ImageFrame.ActualWidth - width) / 2, (ImageFrame.ActualHeight - height) / 2, width, height);
        Canvas.SetLeft(Preview, previewBounds.Left);
        Canvas.SetTop(Preview, previewBounds.Top);
        Preview.Width = width;
        Preview.Height = height;
        RenderOptions.SetBitmapScalingMode(Preview,
            original && zoom >= 1 ? BitmapScalingMode.NearestNeighbor : BitmapScalingMode.HighQuality);
        PreviewScale.Text = original ? $"화면 {zoom * 100:0.#}%" : $"미리보기 {bitmap.PixelWidth} × {bitmap.PixelHeight} px";
        DrawRoi();
    }

    private Point Unscale(Point point, Rect box) => new(
        Math.Clamp((point.X - box.X) * imageWidth / box.Width, 0, imageWidth),
        Math.Clamp((point.Y - box.Y) * imageHeight / box.Height, 0, imageHeight));

    internal void VerifyPreviewLayout()
    {
        var bounds = Preview.TransformToAncestor(RoiCanvas).TransformBounds(new Rect(Preview.RenderSize));
        if (previewBounds.IsEmpty || !PreviewInfo.IsVisible || PreviewScale.Text.Length == 0 ||
            bounds.Width * PreviewDeviceScale() > 2 * imageWidth + .01 ||
            bounds.Height * PreviewDeviceScale() > 2 * imageHeight + .01)
            throw new InvalidDataException("VLM 원본 크기 또는 미리보기 배율을 확인하세요.");
        try
        {
            roiStart = new Point(imageWidth / 4d, imageHeight / 4d);
            roiEnd = new Point(imageWidth * .75, imageHeight * .75);
            DrawRoi();
            var area = new Rect(Canvas.GetLeft(Box), Canvas.GetTop(Box), Box.Width, Box.Height);
            if (!Box.IsVisible || (Unscale(area.TopLeft, bounds) - roiStart.Value).Length > .01 ||
                (Unscale(area.BottomRight, bounds) - roiEnd.Value).Length > .01)
                throw new InvalidDataException("VLM 검사 영역과 원본 픽셀 좌표가 다릅니다.");
        }
        finally
        {
            roiStart = roiEnd = null;
            DrawRoi();
        }
    }

    private void StartRoi(object sender, MouseButtonEventArgs e)
    {
        var bounds = previewBounds;
        var point = e.GetPosition(RoiCanvas);
        if (running || bounds.IsEmpty || !bounds.Contains(point) || !RoiCanvas.CaptureMouse())
            return;
        roiStart = roiEnd = Unscale(point, bounds);
        e.Handled = true;
    }

    private void MoveRoi(object sender, MouseEventArgs e)
    {
        if (roiStart is null || !RoiCanvas.IsMouseCaptured)
            return;
        var bounds = previewBounds;
        if (!bounds.IsEmpty)
            roiEnd = Unscale(e.GetPosition(RoiCanvas), bounds);
        DrawRoi();
    }

    private void FinishRoi(object sender, MouseButtonEventArgs e)
    {
        if (roiStart is Point first && roiEnd is Point end && RoiCanvas.IsMouseCaptured)
        {
            roiStart = roiEnd = null;
            RoiCanvas.ReleaseMouseCapture();
            int l = (int)Math.Floor(Math.Min(first.X, end.X)), t = (int)Math.Floor(Math.Min(first.Y, end.Y));
            int r = (int)Math.Ceiling(Math.Max(first.X, end.X)), b = (int)Math.Ceiling(Math.Max(first.Y, end.Y));
            if (l < r && t < b && Math.Abs(first.X - end.X) >= 1 && Math.Abs(first.Y - end.Y) >= 1)
                Roi.Text = $"{l},{t},{r},{b}";
            DrawRoi();
            e.Handled = true;
        }
    }

    private void LoseRoi(object sender, MouseEventArgs e)
    {
        roiStart = roiEnd = null;
        DrawRoi();
    }

    private void ImageFrameResized(object sender, SizeChangedEventArgs e) => ArrangePreview();
    private void RoiChanged(object sender, TextChangedEventArgs e)
    {
        DrawRoi();
        ResetPrediction();
    }
    private void ClearRoi(object sender, RoutedEventArgs e) => Roi.Clear();

    private void DrawRoi()
    {
        if (Box is null || RegionHint is null)
            return;
        Rect bounds = previewBounds;
        Rect area = Rect.Empty;
        if (roiStart is Point start && roiEnd is Point end)
            area = new(start, end);
        else if (TryRoi(out var coords) && coords is { Length: 4 })
            area = new(new Point(coords[0], coords[1]), new Point(coords[2], coords[3]));
        RegionHint.Text = area.IsEmpty
            ? string.IsNullOrWhiteSpace(Roi.Text) ? "이미지에서 드래그해 영역을 지정하세요." : "x1, y1, x2, y2 좌표를 확인하세요."
            : $"{Math.Ceiling(area.Right) - Math.Floor(area.Left)} × {Math.Ceiling(area.Bottom) - Math.Floor(area.Top)} px";
        if (!area.IsEmpty && imageWidth > 0 && (area.Right > imageWidth || area.Bottom > imageHeight))
        {
            RegionHint.Text = "이미지 범위를 벗어났습니다.";
            area = Rect.Empty;
        }
        if (bounds.IsEmpty || area.IsEmpty || area.Width <= 0 || area.Height <= 0)
        {
            Box.Visibility = Visibility.Collapsed;
            return;
        }
        Box.Visibility = Visibility.Visible;
        Canvas.SetLeft(Box, bounds.X + area.X * bounds.Width / imageWidth);
        Canvas.SetTop(Box, bounds.Y + area.Y * bounds.Height / imageHeight);
        Box.Width = area.Width * bounds.Width / imageWidth;
        Box.Height = area.Height * bounds.Height / imageHeight;
    }

    private bool TryRoi(out int[]? coords)
    {
        coords = null;
        if (string.IsNullOrWhiteSpace(Roi?.Text))
            return true;
        var parts = Roi.Text.Split([',', ' ', '\t'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (parts.Length != 4)
            return false;
        var values = new int[4];
        for (int i = 0; i < 4; i++)
            if (!int.TryParse(parts[i], NumberStyles.None, CultureInfo.InvariantCulture, out values[i]))
                return false;
        if (values[0] >= values[2] || values[1] >= values[3])
            return false;
        coords = values;
        return true;
    }

    private int[]? Coordinates() => TryRoi(out var coords) ? coords
        : throw new InvalidOperationException("검사 영역을 x1,y1,x2,y2 원본 픽셀 좌표로 입력하세요.");

    private async void SaveSample(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || loading || running)
            return;
        try
        {
            if (Preview.Source is null || currentPath != ImagePath.Text.Trim())
                throw new InvalidOperationException("먼저 저장할 이미지를 여세요.");
            if (string.IsNullOrWhiteSpace(Label.Text))
                throw new InvalidOperationException("확인한 클래스 이름을 입력하세요.");
            SampleEditor.IsEnabled = false;
            var reply = await workspace.RequestAsync("vlm_save_sample", new
            {
                data = DataPath.Text.Trim(), image = ImagePath.Text.Trim(), label = Label.Text.Trim(),
                split = (Split.SelectedItem as ComboBoxItem)?.Content?.ToString(), roi = Coordinates(),
            });
            AddLog("데이터 저장 · " + Field(reply, "path"));
            Message.Text = "확인한 영역을 데이터 폴더에 저장했습니다.";
        }
        catch (Exception error)
        {
            Message.Text = error.Message;
        }
        finally
        {
            SampleEditor.IsEnabled = !running && Preview.Source is not null;
        }
    }

    private void SetRunning(bool active)
    {
        running = active;
        PathsPanel.IsEnabled = Modes.IsEnabled = Downloads.IsEnabled = RuntimeState.IsEnabled = !active;
        ImagePicker.IsEnabled = RoiEditor.IsEnabled = !active;
        SampleEditor.IsEnabled = !active && Preview.Source is not null;
        StopButton.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
    }

    private async void Run(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || running || loading || sender is not Button { Tag: string action })
            return;
        if (action == "review" && !await PrepareReviewAsync())
            return;
        try
        {
            if (action is not ("setup" or "compare") && Model.SelectedItem is not VlmModel)
                throw new InvalidOperationException("VLM 모델을 선택하세요.");
            var model = Model.SelectedItem as VlmModel;
            int epochs = 3;
            if (action == "train" && (!int.TryParse(Epochs.Text, NumberStyles.None, CultureInfo.InvariantCulture, out epochs)
                || epochs is < 1 or > 200))
                throw new InvalidOperationException("학습 에폭을 1~200 사이의 정수로 입력하세요.");
            var region = action is "review" or "compare" ? Coordinates() : null;
            if (action == "review" && region is not null && (region[2] > imageWidth || region[3] > imageHeight))
                throw new InvalidOperationException("검사 영역을 이미지 안에 지정하세요.");
            var request = new
            {
                kind = "vlm_job", action, model = model?.Id, project_path = workspace.ProjectPath,
                data = DataPath.Text.Trim(), output = OutputPath.Text.Trim(), @base = BasePath.Text.Trim(),
                adapter = AdapterPath.Text.Trim(), reference = ReferencePath.Text.Trim(), image = ImagePath.Text.Trim(),
                roi = region,
                classes = Classes.Text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                epochs, bits = Bits.SelectedIndex == 0 ? 4 : 8, budget = (Budget.SelectedItem as BudgetOption)?.Value,
                explain = Explain.IsChecked == true, allow_download = Downloads.IsChecked == true,
                setup_python = SetupPython.Text.Trim(), binary = Binary.Text.Trim(), weights = Weights.Text.Trim(),
                normal = NormalClass.Text.Trim(),
            };
            SetRunning(true);
            SetResult("");
            Log.Clear();
            if (action == "compare")
                ComparisonRows.ItemsSource = null;
            Results.SelectedItem = action == "review" ? ResultTab : LogTab;
            if (action == "review")
            {
                receivedPrediction = false;
                Prediction.Text = "이미지 검사 중";
                Observation.Text = "진행 상황은 작업 로그에서 확인할 수 있습니다.";
            }
            Message.Text = $"{((Button)sender).Content} 실행 중";
            var result = await workspace.RunWorkspaceJobAsync(request, "VLM 작업 중", ReadEvent);
            SetResult(Field(result.Output, "result_path"));
            if (action == "train" && Directory.Exists(resultFolder))
                AdapterPath.Text = resultFolder;
            if (action == "setup")
                RuntimeState.Content = "환경 준비 완료";
            if (result.Output.TryGetProperty("report", out var report))
                ShowComparison(report);
            if (action == "review" && !receivedPrediction)
            {
                Prediction.Text = "검사 완료";
                Observation.Text = "작업 로그에서 결과를 확인하세요.";
            }
            Message.Text = "VLM 작업 완료";
        }
        catch (Exception error)
        {
            if (running && action == "review")
            {
                Prediction.Text = "검사를 마치지 못했습니다.";
                Observation.Text = error.Message;
            }
            Message.Text = error.Message;
        }
        finally
        {
            SetRunning(false);
        }
    }

    private void ReadEvent(JsonElement item)
    {
        var args = item.GetProperty("args");
        if (args.GetArrayLength() == 0)
            return;
        switch (Field(item, "event"))
        {
            case "log_message":
                string line = args[0].GetString() ?? "";
                AddLog(line);
                if (InspectMode.IsSelected)
                    DisplayPrediction(line);
                break;
            case "vlm_comparison":
                ShowComparison(args[0]);
                break;
        }
    }

    // The review worker emits its prediction and optional explanation as log
    // events only. Preserve the full stream in Log, including unknown lines.
    private void DisplayPrediction(string line)
    {
        const string prediction = "예측 클래스: ", explanation = "모델의 관찰 설명: ";
        if (line.StartsWith(prediction, StringComparison.Ordinal))
        {
            receivedPrediction = true;
            Prediction.Text = "예측 클래스  ·  " + line[prediction.Length..];
            Observation.Text = $"{Model.Text}  ·  {Path.GetFileName(currentPath)}";
        }
        else if (line.StartsWith(explanation, StringComparison.Ordinal))
            Observation.Text = line[explanation.Length..];
    }

    private void ShowComparison(JsonElement report)
    {
        Results.SelectedItem = ComparisonTab;
        ComparisonRows.ItemsSource = report.GetProperty("models").EnumerateObject().Select(item =>
        {
            var row = item.Value;
            return new ComparisonRow(Field(row.GetProperty("candidate"), "title"),
                $"{Display(row, "correct")}/{Display(row, "evaluated")}", Display(row, "false_accept"),
                Display(row, "false_reject"), Display(row, "abstain"), Display(row, "p50_ms"),
                Display(row, "p95_ms"), row.GetProperty("complete").GetBoolean() ? "완료" : "로그 확인");
        }).ToArray();
    }

    private void AddLog(string value)
    {
        Log.AppendText(value + Environment.NewLine);
        if (Log.Text.Length > 96_000)
            Log.Text = Log.Text[^64_000..];
        Log.ScrollToEnd();
    }

    private void SetResult(string path)
    {
        resultFolder = Directory.Exists(path) ? path : "";
        OpenResultButton.IsEnabled = resultFolder.Length > 0;
    }

    private void OpenResult(object sender, RoutedEventArgs e)
    {
        if (resultFolder.Length == 0)
            return;
        try { Process.Start(new ProcessStartInfo(resultFolder) { UseShellExecute = true }); }
        catch (Exception error) { Message.Text = error.Message; }
    }

    private async void Cancel(object sender, RoutedEventArgs e)
    {
        if (running && workspace is not null)
            await workspace.CancelAsync();
    }

    private static string Field(JsonElement row, string key) =>
        row.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";

    private static string Display(JsonElement row, string key) =>
        row.TryGetProperty(key, out var value) && value.ValueKind != JsonValueKind.Null ? value.ToString() : "—";
}
