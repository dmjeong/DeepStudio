using System.Collections.ObjectModel;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class DatasetPage : UserControl
{
    private sealed record DatasetImage(string Path, string Name, bool Annotated, string? ClassName, bool Reviewed)
    {
        public string Status => Problem ? "연결 확인" : Reviewed ? "검수 완료" : Annotated ? "정답 있음" : "정답 없음";
        public bool Problem { get; init; }
        public string SplitName { get; init; } = "";
        public string Regions { get; init; } = "";
        public string ClassDisplay => ClassName ?? (Regions.Length > 0 ? Regions : "—");
        public string Extension => System.IO.Path.GetExtension(Path).TrimStart('.').ToUpperInvariant();
        public DateTime? Created { get; init; }
        public DateTime? Modified { get; init; }
        public long? Size { get; init; }
        public string SizeText => Size switch
        {
            null => "—", >= 1048576 => $"{Size / 1048576d:N2} MB",
            >= 1024 => $"{Size / 1024d:N1} KB", _ => $"{Size:N0} B"
        };
        public string Caption => string.IsNullOrWhiteSpace(ClassName) ? Status : ClassName;
    }

    private sealed record Label(int Id, string Name, SolidColorBrush Swatch);
    private readonly ObservableCollection<DatasetImage> source = [];
    private readonly uint[] colors = new uint[256];
    private Workspace? workspace;
    private MaskEditing? mask;
    private DatasetImage? loadedImage;
    private WriteableBitmap? overlay;
    private string revision = "";
    private string loadedProject = "";
    private string loadedSplit = "";
    private string datasetTask = "";
    private string imageSearch = "", annotationFilter = "all";
    private int imageWidth;
    private int imageHeight;
    private bool loading;
    private bool stroking;
    private bool editorReady;
    private bool fitMode = true;
    private double screenZoom = 1;
    private int totalImages;

    public DatasetPage()
    {
        InitializeComponent();
        Images.ItemsSource = source;
        // Sorting the explorer must not change the order of Next/Previous in the editor.
        Files.ItemsSource = new System.Windows.Data.ListCollectionView(source);
        InitializeBrushPreview();
        Viewport.SizeChanged += (_, _) => RefitIfNeeded();
        Viewport.IsVisibleChanged += (_, _) => RefitIfNeeded();
        // An ancestor's scale can change without changing the viewport's layout size.
        Viewport.LayoutUpdated += (_, _) =>
        {
            if (loadedImage is not null && Viewport.IsVisible &&
                Math.Abs(screenZoom - Scale.ScaleX * PixelsPerViewportUnit()) > 1e-6)
                RefitIfNeeded();
        };
        InitializeDatasetModes();
        editorReady = true;
        ConfigureTools("");
        UpdateControls();
    }

    private WorkspacePane? imagesPane, toolsPane;
    private bool wideCanvas;

    internal void Attach(Workspace value, bool persistLayout)
    {
        workspace = value;
        _ = new WorkspacePane("dataset-preview", PreviewToggle, PreviewPanel, PreviewGrip, 174, 550, persistLayout);
        PreviewPanel.IsVisibleChanged += (_, _) => RefreshFilePreview();
        imagesPane = new("dataset-images", ImagesToggle, ImagePanel, ImagesGrip, 184, 380, persistLayout);
        toolsPane = new("dataset-tools", ToolsToggle, ToolPanel, ToolsGrip, 248, 390, persistLayout);
        ImagesToggle.Checked += RestoreCanvasFocus;
        ImagesToggle.Unchecked += RestoreCanvasFocus;
        ToolsToggle.Checked += RestoreCanvasFocus;
        ToolsToggle.Unchecked += RestoreCanvasFocus;
        SetWideCanvas(false);
        value.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName is nameof(Workspace.IsBusy) or nameof(Workspace.ProjectPath))
                UpdateControls();
        };
    }

    internal void ResetDocument()
    {
        ++projectRevision;
        activation = Task.CompletedTask;
        loading = true;
        loadedProject = "";
        loadedSplit = "";
        Split.SelectedIndex = 0;
        NewClassName.Clear();
        Classes.ItemsSource = ExplorerClass.ItemsSource = FromClass.ItemsSource = null;
        OrphanPanel.Visibility = Visibility.Collapsed;
        ManageTab.IsChecked = true;
        imageSearch = ImageSearch.Text = "";
        annotationFilter = "all";
        AnnotationFilter.SelectedIndex = 0;
        totalImages = 0;
        More.Visibility = Visibility.Collapsed;
        ClearMask();
        source.Clear();
        ConfigureTools("");
        SetLoading(false);
    }

    internal bool IsDirty => mask?.IsDirty == true || boxEditing?.IsDirty == true || stroking || IsDrawingBox || polygonPoints.Count != 0;

    private Task activation = Task.CompletedTask;
    private int projectRevision;

    internal Task ActivateAsync()
    {
        if (activation.IsCompleted && workspace?.ProjectPath != loadedProject && !IsDirty)
            activation = ReadImagesAsync(false);
        if (IsLabeling) FocusLabelCanvas();
        return activation;
    }

    internal bool CanLeaveImage()
    {
        if (loading) return false;
        if (!IsDirty) return true;
        if (MessageBox.Show(Window.GetWindow(this), "편집 중인 라벨과 초안을 버릴까요?", "데이터셋", MessageBoxButton.YesNo,
            MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes)
            return false;
        ForgetDraft();
        return true;
    }

    internal async Task VerifyEditorAsync()
    {
        await ActivateAsync();
        VerifyImageBatch();
        await EnterLabelModeForSmokeAsync();
        var edited = mask ?? throw new InvalidDataException(Note.Text);
        const int row = 8;
        const int column = 4;
        int where = row * edited.Width + column;
        if (edited.Pixels.Span[where] != 0)
            throw new InvalidDataException("합성 정답의 편집 위치가 배경이 아닙니다.");

        SetZoom(2);
        RectangleTool.IsChecked = true;
        StartRectangle(new(3, 2), 1);
        PreviewRectangle(new(2, 1));
        FinishRectangle(null);
        if (edited.IsDirty || stroking)
            throw new InvalidDataException("사각형 취소가 남긴 변경이 있습니다.");
        StartRectangle(new(3, 2), 1);
        FinishRectangle(new(2, 1));
        SelectMaskTool.IsChecked = true;
        SelectMaskComponent(2, 1);
        DuplicateSelected(this, new RoutedEventArgs());
        if (edited.Pixels.Span[edited.Width + 5] != 1 || selectedComponent?.Bounds != new MaskRect(5, 1, 2, 2))
            throw new InvalidDataException("사각형 또는 연결 영역 복제 결과가 다릅니다.");
        Undo(this, new RoutedEventArgs());
        Undo(this, new RoutedEventArgs());
        if (edited.IsDirty) throw new InvalidDataException("사각형과 복제를 되돌리지 못했습니다.");
        BrushTool.IsChecked = true;
        edited.BeginStroke(column, row, 2, 1);
        RenderChanges();
        edited.EndStroke();
        edited.BeginStroke(column, row, 0, 0);
        RenderChanges();
        edited.EndStroke();
        UpdateControls();
        Undo(this, new RoutedEventArgs());
        if (edited.Pixels.Span[where] != 1)
            throw new InvalidDataException("지우개 되돌리기 결과가 다릅니다.");
        Redo(this, new RoutedEventArgs());
        if (edited.Pixels.Span[where] != 0)
            throw new InvalidDataException("지우개 다시 적용 결과가 다릅니다.");
        PolygonTool.IsChecked = true;
        AddPolygonPoint(new(column + 1.25, row + .5), 1);
        if (polygonPoints.Count != 1 || polygonPoints[0] != new MaskPoint(column + 1.25, row + .5))
            throw new InvalidDataException("기존 라벨 옆에서 다각형 꼭짓점이 입력 위치와 다릅니다.");
        ClearPolygon();
        foreach (var point in new Point[] { new(12, 1), new(19, 1), new(17, 5), new(12, 5) })
            AddPolygonPoint(point, 1);
        if (!FinishPolygonButton.IsEnabled || SaveButton.IsEnabled)
            throw new InvalidDataException("다각형이 열린 동안 저장 버튼 상태가 잘못됐습니다.");
        FinishPolygon();
        BrushTool.IsChecked = true;
        if (edited.Pixels.Span[2 * edited.Width + 14] != 1 || !SaveButton.IsEnabled)
            throw new InvalidDataException("다각형을 그린 뒤 원본 픽셀에 반영되지 않았습니다.");

        var expected = edited.Pixels.ToArray();
        VerifyDatasetModes();
        if (!edited.Pixels.Span.SequenceEqual(expected))
            throw new InvalidDataException("데이터 관리 화면 전환으로 마스크가 달라졌습니다.");
        var image = loadedImage ?? throw new InvalidDataException("선택한 영상이 없습니다.");
        await SaveAnnotationAsync();
        if (edited.IsDirty)
            throw new InvalidDataException(Note.Text);
        await ReadAnnotationAsync(image);
        if (mask is null || !mask.Pixels.Span.SequenceEqual(expected))
            throw new InvalidDataException("저장하고 다시 연 마스크가 편집 픽셀과 다릅니다.");
        await VerifyMaskObjectFlagsAsync(14, 2);

        var origin = draftOrigin ?? throw new InvalidDataException("초안의 원본 상태를 확인하지 못했습니다.");
        var recovered = expected.ToArray();
        recovered[0] = recovered[0] == 0 ? (byte)1 : (byte)0;
        await ModifyDraftAsync(origin, new(origin, recovered, null));
        if (!await RestorePublishedDraftAsync() || mask is not { IsDirty: true } ||
            !mask.Pixels.Span.SequenceEqual(recovered))
            throw new InvalidDataException("초안 복원 결과가 다릅니다.");
        await ReadAnnotationAsync(image);
        await ModifyDraftAsync(origin, null);
        if (mask is null || !mask.Pixels.Span.SequenceEqual(expected))
            throw new InvalidDataException("초안이 정답 파일을 변경했습니다.");
        ShowDraftActions();
        await imageLabelsReady;
        if (RegionList.Items.Count < 2 || RegionList.Items[0] is not ObjectRow { Region: { } region })
            throw new InvalidDataException("다시 연 정답의 라벨 목록이 없습니다.");
        RegionList.SelectedIndex = 0;
        if (selectedComponent?.Bounds != region.Bounds || selectedComponent.ClassId != region.ClassId || IsDirty)
            throw new InvalidDataException("목록과 캔버스의 선택 영역이 다릅니다.");
        BrushTool.IsChecked = true;
        ToolScroll.ScrollToTop();
    }

    // Run on the attached, visible editor in the Windows screenshot smoke test.
    private void VerifyCanvasDisplay()
    {
        double width = Viewport.ActualWidth;
        bool dirty = IsDirty;
        var root = PresentationSource.FromVisual(Viewport)?.RootVisual ??
            throw new InvalidDataException("캔버스 표시 장치가 없습니다.");
        try
        {
            ToggleWideCanvas(this, new());
            UpdateLayout();
            if (!fitMode || Viewport.ActualWidth <= width || Images.IsVisible || Classes.IsVisible || !WideTools.IsVisible)
                throw new InvalidDataException("넓게 보기에서 편집 공간을 확보하지 못했습니다.");
            ActualSize(this, new());
            CheckActualSize();
            // Simulate an additional UI scale while 1:1 is active, independent of the runner's DPI.
            Viewport.LayoutTransform = new ScaleTransform(.8, .8);
            UpdateLayout();
            CheckActualSize();
            ZoomAroundCenter(.5 / PixelsPerViewportUnit());
            if (RenderOptions.GetBitmapScalingMode(ImageSource) != BitmapScalingMode.HighQuality ||
                RenderOptions.GetBitmapScalingMode(MaskOverlay) != BitmapScalingMode.NearestNeighbor)
                throw new InvalidDataException("축소 사진과 마스크의 보간 설정이 올바르지 않습니다.");
        }
        finally
        {
            Viewport.ClearValue(LayoutTransformProperty);
            SetWideCanvas(false);
            FitToViewport();
            UpdateLayout();
        }
        if (dirty != IsDirty || Math.Abs(Viewport.ActualWidth - width) > 1)
            throw new InvalidDataException("화면 조정으로 편집 상태 또는 기본 패널 배치가 달라졌습니다.");

        void CheckActualSize()
        {
            var dpi = VisualTreeHelper.GetDpi(Viewport);
            Rect Bounds(FrameworkElement layer) => layer.TransformToAncestor(root).TransformBounds(new Rect(layer.RenderSize));
            Rect photo = Bounds(ImageSource), labels = Bounds(IsBoxTask ? BoxOverlay : MaskOverlay);
            if (Math.Abs(photo.Width * dpi.DpiScaleX - imageWidth) > .01 ||
                Math.Abs(photo.Height * dpi.DpiScaleY - imageHeight) > .01 ||
                (photo.TopLeft - labels.TopLeft).Length > .01 || (photo.BottomRight - labels.BottomRight).Length > .01 ||
                RenderOptions.GetBitmapScalingMode(ImageSource) != BitmapScalingMode.NearestNeighbor ||
                ZoomReadout.Text != "100%")
                throw new InvalidDataException($"원본 1:1 표시 또는 정답 정렬 오류: {photo}, {labels}, {ZoomReadout.Text}");
        }
    }

    private async void RefreshImages(object sender, RoutedEventArgs e)
    {
        if (workspace is null || loading)
            return;
        if (CanLeaveImage())
            await ReadImagesAsync(false);
        else if (Split.SelectedValue as string != loadedSplit)
        {
            loading = true;
            Split.SelectedValue = loadedSplit;
            loading = false;
        }
    }

    private async void ImportImages(object sender, RoutedEventArgs e)
    {
        if (workspace is null || loading || WorkspaceBusy() || Split.SelectedValue is not string split)
            return;
        var label = ExplorerClass.SelectedItem as Label;
        if (IsImageClassTask && label is null)
        {
            Note.Text = "이미지를 가져올 클래스를 선택하세요.";
            return;
        }
        string project = loadedProject, digest = workspace.DatasetDigest;
        string[] paths;
        if (sender == ImportFolderButton)
        {
            var folder = new OpenFolderDialog { Title = "이미지 폴더 선택 · 하위 폴더 제외" };
            if (folder.ShowDialog(Window.GetWindow(this)) != true)
                return;
            string directory = folder.FolderName;
            SetLoading(true);
            try { paths = await Task.Run(() => FolderImagePaths(directory)); }
            catch (Exception error) { Note.Text = error.Message; return; }
            finally { SetLoading(false); }
            if (paths.Length == 0)
            {
                Note.Text = "선택한 폴더에 이미지가 없습니다. 하위 폴더는 포함하지 않습니다.";
                return;
            }
            string target = IsImageClassTask ? $"{split} / {label?.Name}" : split;
            if (MessageBox.Show(Window.GetWindow(this), $"{folder.FolderName}\n\n바로 아래 이미지 {paths.Length:N0}장을 {target}에 복사할까요?",
                "폴더 추가", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes)
                return;
        }
        else
        {
            var choose = new OpenFileDialog { Multiselect = true, Filter = "이미지|*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff" };
            if (choose.ShowDialog(Window.GetWindow(this)) != true)
                return;
            paths = choose.FileNames;
        }
        if (workspace.ProjectPath != project || loadedProject != project || workspace.DatasetDigest != digest ||
            loadedSplit != split || !CanLeaveImage())
            return;
        await ApplyDatasetEditAsync(new
        {
            action = "import", target_split = split, class_name = label?.Name ?? "", paths,
        }, $"{split}에 이미지 {paths.Length:N0}장을 가져왔습니다.");
    }

    private async void MoreImages(object sender, RoutedEventArgs e) => await ReadImagesAsync(true);

    private async void PreviousImageClick(object sender, RoutedEventArgs e) => await SelectAdjacentCanvasImage(-1);
    private async void NextImageClick(object sender, RoutedEventArgs e) => await SelectAdjacentCanvasImage(1);

    private void SearchKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key != Key.Enter) return;
        e.Handled = true;
        ApplyImageFilter(sender, e);
    }

    private void AnnotationFilterChanged(object sender, SelectionChangedEventArgs e)
    {
        if (editorReady && !loading && loadedProject.Length > 0 && AnnotationFilter.SelectedValue is string value && value != annotationFilter)
            ApplyImageFilter(sender, e);
    }

    private async void ApplyImageFilter(object sender, RoutedEventArgs e)
    {
        if (!CanLeaveImage())
        {
            AnnotationFilter.SelectedValue = annotationFilter;
            return;
        }
        imageSearch = ImageSearch.Text.Trim();
        annotationFilter = AnnotationFilter.SelectedValue as string ?? "all";
        await ReadImagesAsync(false);
    }

    private async Task ReadImagesAsync(bool append)
    {
        if (workspace is null || loading || Split.SelectedValue is not string split)
            return;
        int session = projectRevision;
        string project = workspace.ProjectPath;
        if (workspace.DatasetTask == "anomaly" && split == "val")
            split = "train";
        if (string.IsNullOrWhiteSpace(project))
        {
            ResetDocument();
            Note.Text = "프로젝트를 먼저 여세요.";
            return;
        }

        DatasetImage? open = null;
        SetLoading(true);
        try
        {
            var list = await workspace.RequestAsync("dataset_list", new
            {
                project_path = project, split, offset = append ? source.Count : 0, limit = 200,
                search = imageSearch, annotation = annotationFilter
            });
            if (session != projectRevision) return;
            if (!append)
            {
                source.Clear();
                ClearMask();
                ConfigureTools(Text(list, "task"));
                UpdateOrphans(list.GetProperty("orphan_masks"), split);
                Array.Clear(colors);
                colors[255] = 0x74808080;
                Classes.ItemsSource = list.GetProperty("classes").EnumerateArray().Select(row =>
                {
                    int id = row.GetProperty("id").GetInt32();
                    var rgb = row.GetProperty("rgb");
                    var color = Color.FromRgb(rgb[0].GetByte(), rgb[1].GetByte(), rgb[2].GetByte());
                    if (id < 255)
                        colors[id] = 0x90000000u | (uint)(color.R << 16 | color.G << 8 | color.B);
                    return new Label(id, Text(row, "name"), new SolidColorBrush(color));
                }).ToArray();
                Classes.SelectedIndex = 0;
                ExplorerClass.ItemsSource = FromClass.ItemsSource = Classes.ItemsSource;
                FromClass.SelectedIndex = 0;
                ExplorerClass.SelectedIndex = SupportsLabels && Classes.Items.Count > 1 ? 1 : 0;
                loadedProject = project;
                loadedSplit = split;
            }
            foreach (var row in list.GetProperty("images").EnumerateArray())
                source.Add(ExplorerRow(row, split));
            totalImages = list.GetProperty("total").GetInt32();
            More.Visibility = source.Count < totalImages ? Visibility.Visible : Visibility.Collapsed;
            if (!append)
            {
                open = source.FirstOrDefault();
                Images.SelectedItem = open;
                Files.SelectedItem = open;
                if (open is not null) Files.ScrollIntoView(open);
                Note.Text = open is null ? "선택한 조건에 맞는 이미지가 없습니다." : "";
            }
            else Note.Text = $"전체 {totalImages:N0}장 중 {source.Count:N0}장을 불러왔습니다.";
        }
        catch (Exception error) { if (session == projectRevision) Note.Text = error.Message; }
        finally { if (session == projectRevision) SetLoading(false); }
        if (session == projectRevision && open is not null && IsLabeling)
            await ReadAnnotationAsync(open);
    }

    private async void LoadMask(object sender, SelectionChangedEventArgs e)
    {
        if (loading || workspace is null || Images.SelectedItem is not DatasetImage image || image.Path == loadedImage?.Path)
            return;
        if (!CanLeaveImage())
        {
            loading = true;
            Images.SelectedItem = loadedImage;
            loading = false;
            return;
        }
        await ReadAnnotationAsync(image);
    }

    private async Task ReadAnnotationAsync(DatasetImage image)
    {
        if (workspace is null)
            return;
        int session = projectRevision;
        SetLoading(true);
        try
        {
            ClearMask();
            var photo = new BitmapImage();
            photo.BeginInit();
            photo.CacheOption = BitmapCacheOption.OnLoad;
            photo.UriSource = new Uri(image.Path, UriKind.Absolute);
            photo.EndInit();
            imageWidth = photo.PixelWidth;
            imageHeight = photo.PixelHeight;
            loadedImage = image;
            Canvas.Width = imageWidth;
            Canvas.Height = imageHeight;
            SetAnnotationPhoto(photo);
            ImageName.Text = Path.GetFileNameWithoutExtension(image.Path);
            FitToViewport();
            if (datasetTask == "segment" || IsBoxTask)
            {
                var record = await workspace.RequestAsync(IsBoxTask ? "boxes_open" : "mask_open",
                    new { project_path = loadedProject, split = loadedSplit, path = image.Path });
                if (imageWidth != record.GetProperty("width").GetInt32() || imageHeight != record.GetProperty("height").GetInt32())
                    throw new InvalidDataException("원본 이미지와 정답의 크기가 다릅니다.");
                if (session != projectRevision) return;
                revision = Text(record, "revision");
                loadedImage = image with { Reviewed = IsReviewed(record) };
                draftClassContract = record.GetProperty("class_names").GetRawText();
                if (IsBoxTask)
                    LoadBoxes(record);
                else
                    LoadMaskObjects(record, replaceEditor: true);
            }
            BeginDraftTracking();
            Note.Text = "Ctrl + 휠로 확대 · 가운데 버튼을 누른 채 이동";
        }
        catch (Exception error)
        {
            if (session != projectRevision) return;
            if (ImageSource.Source is null)
            {
                ClearMask();
                Images.SelectedItem = null;
            }
            else
            {
                SetWideCanvas(false);
                // An unmatched mask intentionally blocks mask_open. Keep the decoded
                // original selected so it can be relinked without allowing an overwrite.
                ClearAnnotations();
                if (OrphanPanel.Visibility == Visibility.Visible && !image.Annotated)
                {
                    ManageTab.IsChecked = true;
                    OrphanPanel.BringIntoView();
                }
            }
            Note.Text = error.Message;
        }
        finally
        {
            if (session == projectRevision)
            {
                SetLoading(false);
                if (IsLabeling) FocusLabelCanvas();
            }
        }
    }

    private async void Save(object sender, RoutedEventArgs e) => await SaveAnnotationAsync();

    private void BeginStroke(object sender, MouseButtonEventArgs e)
    {
        if (!IsLabeling) return;
        if (IsBoxTask)
        {
            BeginBox(e);
            return;
        }
        if (mask is null || loading || WorkspaceBusy() || (EraseTool.IsChecked != true && Classes.SelectedItem is not Label))
            return;
        var point = e.GetPosition(Canvas);
        if (point.X < 0 || point.Y < 0 || point.X >= mask.Width || point.Y >= mask.Height)
            return;
        if (SelectMaskTool.IsChecked == true)
        {
            SelectMaskComponent((int)point.X, (int)point.Y);
            e.Handled = true;
            return;
        }
        if (PolygonTool.IsChecked == true)
        {
            AddPolygonPoint(point, e.ClickCount);
            e.Handled = true;
            return;
        }
        bool erasing = EraseTool.IsChecked == true;
        byte id = erasing ? (byte)0 : checked((byte)((Label)Classes.SelectedItem).Id);
        Canvas.Focus();
        if (RectangleTool.IsChecked == true)
        {
            if (Canvas.CaptureMouse()) StartRectangle(point, id);
            e.Handled = true;
            return;
        }
        if (FillTool.IsChecked == true)
        {
            bool changed = mask.FillConnected((int)point.X, (int)point.Y, id);
            if (changed)
                RenderChanges();
            UpdateControls();
            Note.Text = changed ? "연결된 영역의 클래스를 변경했습니다." : "변경할 픽셀이 없습니다.";
            e.Handled = true;
            return;
        }
        int x = (int)point.X, y = (int)point.Y;
        byte? existingClass = !erasing && BrushBackgroundOnly.IsChecked == true ? (byte)0 : null;
        MaskGridFootprint? region = null;
        if (erasing && EraseScope.SelectedIndex == 1)
        {
            if (Classes.SelectedItem is not Label selectedClass)
            {
                Note.Text = "지울 클래스를 먼저 선택하세요.";
                return;
            }
            existingClass = checked((byte)selectedClass.Id);
        }
        else if (erasing && EraseScope.SelectedIndex == 2)
        {
            if (mask.GridSeed(x, y) is not { } seed)
            {
                Note.Text = "지울 라벨 영역 안에서 시작하세요.";
                return;
            }
            region = new MaskGridFootprint(seed);
        }
        if (!Canvas.CaptureMouse())
            return;
        mask.BeginStroke(x, y, (int)BrushRadius.Value, id, square: BrushTip.SelectedIndex == 1,
            existingClass: existingClass, region: region);
        stroking = true;
        RenderChanges();
        e.Handled = true;
    }

    private void ContinueStroke(object sender, MouseEventArgs e)
    {
        if (!IsLabeling) return;
        if (IsBoxTask)
        {
            ContinueBox(e);
            return;
        }
        if (polygonPoints.Count != 0)
        {
            PreviewPolygon(e.GetPosition(Canvas));
            return;
        }
        if (!stroking || mask is null)
            return;
        var point = e.GetPosition(Canvas);
        if (rectangleStart is not null)
        {
            PreviewRectangle(point);
            return;
        }
        mask.ContinueStroke((int)point.X, (int)point.Y);
        RenderChanges();
    }

    private void EndStroke(object sender, MouseButtonEventArgs e)
    {
        if (!IsLabeling) return;
        if (IsBoxTask)
        {
            EndBox(e);
            return;
        }
        if (!stroking || mask is null)
            return;
        if (rectangleStart is not null)
        {
            FinishRectangle(e.GetPosition(Canvas));
            e.Handled = true;
            return;
        }
        ContinueStroke(sender, e);
        stroking = false;
        mask.EndStroke();
        Canvas.ReleaseMouseCapture();
        UpdateControls();
        e.Handled = true;
    }

    private void CaptureLost(object sender, MouseEventArgs e)
    {
        if (IsBoxTask)
        {
            CancelBoxDrag();
            return;
        }
        if (!stroking || mask is null)
            return;
        if (rectangleStart is not null)
        {
            FinishRectangle(null);
            return;
        }
        stroking = false;
        mask.CancelStroke();
        RenderChanges();
        UpdateControls();
    }

    private void RenderChanges()
    {
        if (mask?.DirtyRegion is { } box)
            Render(box.X, box.Y, box.Width, box.Height);
    }

    private void Render(int x, int y, int width, int height)
    {
        if (mask is null || overlay is null)
            return;
        var patch = new uint[checked(width * height)];
        var indices = mask.Pixels.Span;
        for (var row = 0; row < height; row++)
        {
            int from = (y + row) * mask.Width + x;
            for (var column = 0; column < width; column++)
            {
                int index = from + column;
                byte classId = indices[index];
                patch[row * width + column] = IsMaskObjectHidden(index, classId) ? 0 : colors[classId];
            }
        }
        overlay.WritePixels(new Int32Rect(x, y, width, height), patch, width * 4, 0);
    }

    private void ClearAnnotations()
    {
        FinishRectangle(null);
        EndGridPick();
        draftTimer?.Stop();
        draftOrigin = null;
        ShowDraftActions();
        ClearMaskSelection();
        ClearMaskObjects();
        mask = null;
        ClearPolygon();
        ClearBoxes();
        MaskOverlay.Source = null;
        overlay = null;
        revision = "";
    }

    private void ClearMask()
    {
        ClearAnnotations();
        loadedImage = null;
        ImageName.Clear();
        imageWidth = imageHeight = 0;
        Canvas.Width = Canvas.Height = 0;
        Viewport.ScrollToHome();
        SetAnnotationPhoto(null);
        ZoomReadout.Text = "";
        UpdateControls();
    }

    private void SetLoading(bool value)
    {
        loading = value;
        Split.IsEnabled = !value;
        Images.IsEnabled = !value;
        UpdateControls();
    }

    private bool WorkspaceBusy() => workspace?.IsBusy == true;

    private void UpdateControls()
    {
        if (!editorReady)
            return;
        bool ready = !loading && !WorkspaceBusy() && !stroking && !IsDrawingBox && polygonPoints.Count == 0;
        RefreshButton.IsEnabled = SearchButton.IsEnabled = ImageSearch.IsEnabled =
            AnnotationFilter.IsEnabled = More.IsEnabled = !loading && !WorkspaceBusy();
        ImageCount.Text = totalImages > source.Count ? $"{source.Count:N0} / {totalImages:N0}" : $"{source.Count:N0}장";
        NoPhoto.Visibility = loadedImage is null ? Visibility.Visible : Visibility.Collapsed;
        EmptyHint.Text = loading ? "이미지를 불러오는 중입니다." : loadedProject.Length == 0 ? "프로젝트를 먼저 여세요." :
            source.Count == 0 ? "이미지를 가져오거나 필터를 변경하세요." : "왼쪽 목록에서 이미지를 선택하세요.";
        FileTitle.Text = loadedImage is null ? "이미지 뷰어" : $"{loadedImage.Name}   ·   {imageWidth} × {imageHeight} px";
        int index = loadedImage is null ? -1 : FindImage(loadedImage.Path);
        PreviousImage.IsEnabled = ready && index > 0;
        NextImage.IsEnabled = ready && index >= 0 && index + 1 < totalImages;
        ZoomTools.IsEnabled = loadedImage is not null;
        if (!loading && loadedImage is null) SetWideCanvas(false);
        WideCanvasButton.IsEnabled = loadedImage is not null || wideCanvas;
        UndoButton.IsEnabled = ready && (mask?.CanUndo == true || boxEditing?.CanUndo == true);
        RedoButton.IsEnabled = ready && (mask?.CanRedo == true || boxEditing?.CanRedo == true);
        SaveButton.IsEnabled = ready && (mask?.IsDirty == true || boxEditing?.IsDirty == true);
        ImportFolderButton.IsEnabled = ImportButton.IsEnabled = ready && !string.IsNullOrWhiteSpace(loadedProject);
        UpdateExplorer(ready);
        ModeHint.Text = DatasetHint();
        ManageTab.IsEnabled = !stroking && !boxDragging;
        UpdateBoxControls(ready);
        FinishPolygonButton.IsEnabled = !loading && !WorkspaceBusy() && polygonPoints.Count >= 3;
        DraftActions.IsEnabled = ready && !IsDirty;
        QueueDraft(ready);
        if (gridPickMask is not null && !IsLabeling)
            Note.Text = "";
        UpdateGridControls(ready && IsLabeling);
        UpdateImageLabels(ready);
        UpdateReviewControls(ready);
        UpdateMaskSelectionControls(ready);
        UpdateMaskObjectControls(ready);
        Classes.IsEnabled = !loading && !WorkspaceBusy() && !stroking && !IsDrawingBox && polygonPoints.Count == 0;
        RefreshBrushPreview();
    }

    private void Undo(object sender, RoutedEventArgs e)
    {
        if (UndoButton.IsEnabled && boxEditing?.Undo() == true)
            RedrawBoxes();
        else if (UndoButton.IsEnabled && mask?.Undo() == true)
            RenderChanges();
        UpdateControls();
    }

    private void Redo(object sender, RoutedEventArgs e)
    {
        if (RedoButton.IsEnabled && boxEditing?.Redo() == true)
            RedrawBoxes();
        else if (RedoButton.IsEnabled && mask?.Redo() == true)
            RenderChanges();
        UpdateControls();
    }

    private async void CanvasKey(object sender, KeyEventArgs e)
    {
        if (!IsLabeling) return;
        if (e.Key == Key.Escape && rectangleStart is not null)
        {
            FinishRectangle(null);
            e.Handled = true;
            return;
        }
        if (loading || stroking)
            return;
        if (polygonPoints.Count != 0 && Keyboard.Modifiers == ModifierKeys.None && e.Key is Key.Escape or Key.Back or Key.Enter)
        {
            if (e.Key == Key.Escape)
                ClearPolygon();
            else if (e.Key == Key.Back)
            {
                polygonPoints.RemoveAt(polygonPoints.Count - 1);
                PreviewPolygon(null);
            }
            else
                FinishPolygon();
            UpdateControls();
            e.Handled = true;
            return;
        }
        if (e.Key == Key.Escape && IsBoxTask)
        {
            CancelBox();
            e.Handled = true;
            return;
        }
        if (e.Key == Key.Escape && selectedComponent is not null)
        {
            ClearMaskSelection();
            UpdateControls();
            e.Handled = true;
            return;
        }
        if (Keyboard.Modifiers == ModifierKeys.None && TryClassShortcut(e.Key))
        {
            e.Handled = true;
            return;
        }
        await RunCanvasShortcut(sender, e);
    }

    private void ToggleOverlay(object sender, RoutedEventArgs e)
    {
        double opacity = ShowOverlay?.IsChecked == true ? (OverlayOpacity?.Value ?? 100) / 100 : 0;
        if (MaskOverlay is not null)
            MaskOverlay.Opacity = opacity;
        if (BoxOverlay is not null)
            BoxOverlay.Opacity = opacity;
    }

    private void ZoomWithWheel(object sender, MouseWheelEventArgs e)
    {
        if (Keyboard.Modifiers != ModifierKeys.Control || loadedImage is null)
            return;
        Point anchor = e.GetPosition(Canvas);
        Point cursor = e.GetPosition(Viewport);
        SetZoom(Scale.ScaleX * (e.Delta > 0 ? 1.25 : .8));
        Viewport.UpdateLayout();
        Point translated = Canvas.TranslatePoint(anchor, Viewport);
        Viewport.ScrollToHorizontalOffset(Viewport.HorizontalOffset + translated.X - cursor.X);
        Viewport.ScrollToVerticalOffset(Viewport.VerticalOffset + translated.Y - cursor.Y);
        e.Handled = true;
    }

    private void ZoomIn(object sender, RoutedEventArgs e) => ZoomAroundCenter(Scale.ScaleX * 1.25);
    private void ZoomOut(object sender, RoutedEventArgs e) => ZoomAroundCenter(Scale.ScaleX * .8);
    private void Fit(object sender, RoutedEventArgs e)
    {
        FitToViewport();
        Canvas.Focus();
    }
    private void ActualSize(object sender, RoutedEventArgs e) => ZoomAroundCenter(1 / PixelsPerViewportUnit());

    private void ToggleWideCanvas(object sender, RoutedEventArgs e)
    {
        if (stroking || boxDragging || panButton is not null) return;
        Point center = ViewCenter();
        if (!wideCanvas && BothPanesHidden)
            ImagesToggle.IsChecked = ToolsToggle.IsChecked = true;
        else
            SetWideCanvas(!wideCanvas);
        if (loadedImage is null) return;
        if (!fitMode) CenterOn(center);
        Canvas.Focus();
    }

    private void RestoreCanvasFocus(object sender, RoutedEventArgs e)
    {
        SetWideCanvas(false);
        if (IsLabeling) FocusLabelCanvas();
    }

    private bool BothPanesHidden => ImagesToggle.IsChecked != true && ToolsToggle.IsChecked != true;

    private void SetWideCanvas(bool wide)
    {
        wideCanvas = wide;
        imagesPane?.HideTemporarily(wide);
        toolsPane?.HideTemporarily(wide);
        WideTools.Visibility = IsLabeling && ToolPanel.Visibility == Visibility.Collapsed
            ? Visibility.Visible : Visibility.Collapsed;
        WideCanvasButton.Content = wide || BothPanesHidden ? "패널 복원" : "넓게 보기";
    }

    private Point ViewCenter() =>
        Viewport.TranslatePoint(new(Viewport.ViewportWidth / 2, Viewport.ViewportHeight / 2), Canvas);

    private void ZoomAroundCenter(double factor)
    {
        if (loadedImage is null) return;
        Point anchor = ViewCenter();
        SetZoom(factor);
        CenterOn(anchor);
        Canvas.Focus();
    }

    private void CenterOn(Point anchor)
    {
        Viewport.UpdateLayout();
        Viewport.ScrollToHorizontalOffset(anchor.X * Scale.ScaleX - Viewport.ViewportWidth / 2);
        Viewport.ScrollToVerticalOffset(anchor.Y * Scale.ScaleY - Viewport.ViewportHeight / 2);
    }

    private void FitToViewport()
    {
        SetFitMode(true);
        RefitIfNeeded();
    }

    private void SetFitMode(bool fit)
    {
        fitMode = fit;
        // A resize can temporarily measure the old, larger image before SizeChanged
        // recalculates its scale. Auto scrollbars would reserve space for that stale
        // extent and move the origin during the next arrange pass.
        var bars = fit ? ScrollBarVisibility.Disabled : ScrollBarVisibility.Auto;
        Viewport.HorizontalScrollBarVisibility = Viewport.VerticalScrollBarVisibility = bars;
        if (fit) FitButton.Background = (Brush)FindResource("Accent");
        else FitButton.ClearValue(BackgroundProperty);
    }

    private void RefitIfNeeded()
    {
        if (loadedImage is null || !Viewport.IsVisible || Viewport.ActualWidth <= 8 || Viewport.ActualHeight <= 8)
            return;
        if (!fitMode)
        {
            // Keep a manual zoom (including 1:1) in device pixels across monitor and shell changes.
            double factor = screenZoom / PixelsPerViewportUnit();
            if (Math.Abs(Scale.ScaleX - factor) > 1e-8) SetZoom(factor);
            return;
        }
        // Measure the full frame so showing scrollbars at a manual zoom never affects the next fit.
        SetZoom(Math.Min((Viewport.ActualWidth - 8) / imageWidth, (Viewport.ActualHeight - 8) / imageHeight), fit: true);
    }

    private double PixelsPerViewportUnit()
    {
        // Include the shell's uniform LayoutTransform but exclude the canvas's own image zoom.
        double dpi = VisualTreeHelper.GetDpi(Viewport).DpiScaleX;
        if (PresentationSource.FromVisual(Viewport)?.RootVisual is not Visual root) return dpi;
        double shell = Viewport.TransformToAncestor(root).TransformBounds(new Rect(0, 0, 1, 1)).Width;
        return shell > 0 && double.IsFinite(shell) ? dpi * shell : dpi;
    }

    private void SetZoom(double factor, bool fit = false)
    {
        if (fitMode != fit) SetFitMode(fit);
        Scale.ScaleX = Scale.ScaleY = Math.Clamp(factor, .0001, 16);
        BoxOverlay.DrawingScale = Scale.ScaleX;
        screenZoom = Scale.ScaleX * PixelsPerViewportUnit();
        bool actual = !fit && Math.Abs(screenZoom - 1) < 1e-8;
        if (actual) ActualSizeButton.Background = (Brush)FindResource("Accent");
        else ActualSizeButton.ClearValue(BackgroundProperty);
        // Filter the photograph only when reducing it. Class boundaries always remain discrete.
        RenderOptions.SetBitmapScalingMode(ImageSource,
            screenZoom < 1 - 1e-8 ? BitmapScalingMode.HighQuality : BitmapScalingMode.NearestNeighbor);
        ZoomReadout.Text = $"{screenZoom * 100:0.#}%";
        RefreshBrushPreview();
    }

    private static string Text(JsonElement element, string property) =>
        element.GetProperty(property).GetString() ?? throw new InvalidDataException($"응답 필드가 비어 있습니다. {property}");
}
