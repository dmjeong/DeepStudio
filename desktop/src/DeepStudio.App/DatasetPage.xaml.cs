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
    private sealed record DatasetImage(string Path, string Name, bool Annotated, string? ClassName)
    {
        public string Caption => ClassName is not null ? Name : Annotated ? $"{Name} · 정답" : Name;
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

    public DatasetPage()
    {
        InitializeComponent();
        Images.ItemsSource = source;
    }

    internal void Attach(Workspace value)
    {
        workspace = value;
        value.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName is nameof(Workspace.IsBusy) or nameof(Workspace.ProjectPath))
                UpdateControls();
        };
    }

    internal void ResetDocument()
    {
        loadedProject = "";
        loadedSplit = "";
        imageSearch = ImageSearch.Text = "";
        annotationFilter = "all";
        AnnotationFilter.SelectedIndex = 0;
        ClearMask();
        source.Clear();
        ConfigureTools("");
        UpdateControls();
    }

    internal bool IsDirty => mask?.IsDirty == true || boxEditing?.IsDirty == true || stroking || IsDrawingBox || polygonPoints.Count != 0;

    internal async Task ActivateAsync()
    {
        if (workspace?.ProjectPath != loadedProject && !IsDirty)
            await ReadImagesAsync(false);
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
        await ReadAnnotationAsync(source.First());
        var edited = mask ?? throw new InvalidDataException(Note.Text);
        const int row = 8;
        const int column = 4;
        int where = row * edited.Width + column;
        if (edited.Pixels.Span[where] != 0)
            throw new InvalidDataException("합성 정답의 편집 위치가 배경이 아닙니다.");

        SetZoom(2);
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
        if (!edited.FillPolygon([new(12, 1), new(19, 1), new(17, 5), new(12, 5)], 1) ||
            edited.Pixels.Span[2 * edited.Width + 14] != 1)
            throw new InvalidDataException("다각형을 그린 뒤 원본 픽셀에 반영되지 않았습니다.");
        RenderChanges();
        UpdateControls();

        var expected = edited.Pixels.ToArray();
        var image = loadedImage ?? throw new InvalidDataException("선택한 영상이 없습니다.");
        await SaveMaskAsync();
        if (edited.IsDirty)
            throw new InvalidDataException(Note.Text);
        await ReadAnnotationAsync(image);
        if (mask is null || !mask.Pixels.Span.SequenceEqual(expected))
            throw new InvalidDataException("저장하고 다시 연 마스크가 편집 픽셀과 다릅니다.");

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
        var choose = new OpenFileDialog { Multiselect = true, Filter = "이미지|*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff" };
        if (choose.ShowDialog(Window.GetWindow(this)) != true || !CanLeaveImage())
            return;
        await ImportImagesAsync(split, choose.FileNames);
    }

    private async Task ImportImagesAsync(string split, string[] paths)
    {
        if (workspace is null)
            return;
        SetLoading(true);
        try
        {
            var label = Classes.SelectedItem as Label;
            if (workspace.DatasetTask is "classify" or "anomaly" && label is null)
                throw new InvalidOperationException("이미지를 가져올 클래스를 선택하세요.");
            await workspace.EditDatasetAsync(new { action = "import", target_split = split, class_name = label?.Name ?? "", paths });
        }
        catch (Exception error)
        {
            Note.Text = error.Message;
            return;
        }
        finally { SetLoading(false); }
        await ReadImagesAsync(false);
    }

    private async void MoreImages(object sender, RoutedEventArgs e) => await ReadImagesAsync(true);

    private async void ApplyImageFilter(object sender, RoutedEventArgs e)
    {
        if (!CanLeaveImage())
            return;
        imageSearch = ImageSearch.Text.Trim();
        annotationFilter = AnnotationFilter.SelectedValue as string ?? "all";
        await ReadImagesAsync(false);
    }

    private async Task ReadImagesAsync(bool append)
    {
        if (workspace is null || loading || Split.SelectedValue is not string split)
            return;
        string project = workspace.ProjectPath;
        if (workspace.DatasetTask == "anomaly" && split == "val")
            split = "train";
        if (string.IsNullOrWhiteSpace(project))
        {
            ClearMask();
            source.Clear();
            ConfigureTools("");
            Note.Text = "프로젝트를 먼저 여세요.";
            return;
        }

        SetLoading(true);
        try
        {
            var list = await workspace.RequestAsync("dataset_list", new
            {
                project_path = project, split, offset = append ? source.Count : 0, limit = 200,
                search = imageSearch, annotation = annotationFilter
            });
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
                loadedProject = project;
                loadedSplit = split;
            }
            foreach (var row in list.GetProperty("images").EnumerateArray())
                source.Add(new(Text(row, "path"), Text(row, "name"), row.GetProperty("annotated").GetBoolean(),
                    row.GetProperty("class_name").GetString()));
            int total = list.GetProperty("total").GetInt32();
            More.Visibility = source.Count < total ? Visibility.Visible : Visibility.Collapsed;
            Note.Text = total == 0 ? "선택한 분할에 이미지가 없습니다." : $"{total:N0}장 · 이미지를 선택해 정답을 편집하세요.";
        }
        catch (Exception error) { Note.Text = error.Message; }
        finally { SetLoading(false); }
    }

    private async void LoadMask(object sender, SelectionChangedEventArgs e)
    {
        if (loading || workspace is null || Images.SelectedItem is not DatasetImage image || image == loadedImage)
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
            ImageSource.Source = photo;
            ImageName.Text = Path.GetFileNameWithoutExtension(image.Path);
            SetImageClassLabel(image);
            FitToViewport();
            if (datasetTask == "segment" || IsBoxTask)
            {
                var record = await workspace.RequestAsync(IsBoxTask ? "boxes_open" : "mask_open",
                    new { project_path = loadedProject, split = loadedSplit, path = image.Path });
                if (imageWidth != record.GetProperty("width").GetInt32() || imageHeight != record.GetProperty("height").GetInt32())
                    throw new InvalidDataException("원본 이미지와 정답의 크기가 다릅니다.");
                revision = Text(record, "revision");
                draftClassContract = record.GetProperty("class_names").GetRawText();
                if (IsBoxTask)
                    LoadBoxes(record);
                else
                {
                    var locked = record.TryGetProperty("locked_bits_b64", out var bits) ? bits.GetString() : null;
                    mask = new(imageWidth, imageHeight, Convert.FromBase64String(Text(record, "indices_b64")),
                        locked is null ? [] : Convert.FromBase64String(locked));
                    overlay = new(imageWidth, imageHeight, 96, 96, PixelFormats.Bgra32, null);
                    MaskOverlay.Source = overlay;
                    Render(0, 0, imageWidth, imageHeight);
                }
            }
            BeginDraftTracking();
            Note.Text = $"{image.Name} · {imageWidth} × {imageHeight} px";
        }
        catch (Exception error)
        {
            if (loadedImage is null)
                ClearMask();
            Note.Text = error.Message;
        }
        finally { SetLoading(false); }
    }

    private async Task SaveMaskAsync()
    {
        if (workspace is null || loadedImage is null || mask is null || loading || stroking || WorkspaceBusy() || polygonPoints.Count != 0 || !mask.IsDirty)
            return;
        SetLoading(true);
        try
        {
            var record = await workspace.RequestAsync("mask_save", new
            {
                project_path = loadedProject, split = loadedSplit, path = loadedImage.Path, revision,
                indices_b64 = Convert.ToBase64String(mask.Pixels.Span),
            });
            revision = Text(record, "revision");
            mask.MarkSaved();
            workspace.AcceptDatasetRevision(record);
            Note.Text = $"{loadedImage.Name} 정답을 저장했습니다.";
            await FinishDraftAsync();
        }
        catch (Exception error) { Note.Text = error.Message; }
        finally { SetLoading(false); }
    }

    private async void Save(object sender, RoutedEventArgs e) => await SaveAnnotationAsync();

    internal Task SaveAnnotationAsync() => IsBoxTask ? SaveBoxesAsync() : SaveMaskAsync();

    private void BeginStroke(object sender, MouseButtonEventArgs e)
    {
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
        if (PolygonTool.IsChecked == true)
        {
            AddPolygonPoint(point, e.ClickCount);
            e.Handled = true;
            return;
        }
        byte id = EraseTool.IsChecked == true ? (byte)0 : checked((byte)((Label)Classes.SelectedItem).Id);
        Canvas.Focus();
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
        if (!Canvas.CaptureMouse())
            return;
        mask.BeginStroke((int)point.X, (int)point.Y, (int)BrushRadius.Value, id, square: BrushTip.SelectedIndex == 1);
        stroking = true;
        RenderChanges();
        e.Handled = true;
    }

    private void ContinueStroke(object sender, MouseEventArgs e)
    {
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
        mask.ContinueStroke((int)point.X, (int)point.Y);
        RenderChanges();
    }

    private void EndStroke(object sender, MouseButtonEventArgs e)
    {
        if (IsBoxTask)
        {
            EndBox(e);
            return;
        }
        if (!stroking || mask is null)
            return;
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
                patch[row * width + column] = colors[indices[from + column]];
        }
        overlay.WritePixels(new Int32Rect(x, y, width, height), patch, width * 4, 0);
    }

    private void ClearMask()
    {
        draftTimer?.Stop();
        draftOrigin = null;
        ShowDraftActions();
        mask = null;
        ClearPolygon();
        ClearBoxes();
        loadedImage = null;
        imageWidth = imageHeight = 0;
        ImageSource.Source = null;
        MaskOverlay.Source = null;
        overlay = null;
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
        if (UndoButton is null)
            return;
        bool ready = !loading && !WorkspaceBusy() && !stroking && !IsDrawingBox && polygonPoints.Count == 0;
        UndoButton.IsEnabled = ready && (mask?.CanUndo == true || boxEditing?.CanUndo == true);
        RedoButton.IsEnabled = ready && (mask?.CanRedo == true || boxEditing?.CanRedo == true);
        SaveButton.IsEnabled = ready && (mask?.IsDirty == true || boxEditing?.IsDirty == true);
        ImportButton.IsEnabled = !loading && !WorkspaceBusy() && !string.IsNullOrWhiteSpace(loadedProject);
        MoveImageButton.IsEnabled = ready && loadedImage is not null;
        ChangeImageClassButton.IsEnabled = ready && loadedImage is not null && (datasetTask == "classify" ||
            datasetTask == "anomaly" && loadedSplit == "test");
        UpdateBoxControls(ready);
        UpdateDatasetManagementControls(ready);
        FinishPolygonButton.IsEnabled = !loading && !WorkspaceBusy() && polygonPoints.Count >= 3;
        DraftActions.IsEnabled = ready && !IsDirty;
        QueueDraft(ready);
        UpdateGridControls(ready);
        UpdateAssistControls(ready);
        Classes.IsEnabled = !loading && !WorkspaceBusy() && !IsDrawingBox && polygonPoints.Count == 0;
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
        if (loading || stroking)
            return;
        if (polygonPoints.Count != 0 && e.Key is Key.Escape or Key.Back or Key.Enter)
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
        if (e.Key == Key.Delete && DeleteBoxButton.IsEnabled)
        {
            DeleteBox(sender, e);
            e.Handled = true;
            return;
        }
        if (Keyboard.Modifiers != ModifierKeys.Control)
            return;
        if (e.Key == Key.Z) Undo(sender, e);
        else if (e.Key == Key.Y) Redo(sender, e);
        else if (e.Key == Key.S) await SaveAnnotationAsync();
        else return;
        e.Handled = true;
    }

    private void ToggleOverlay(object sender, RoutedEventArgs e)
    {
        if (MaskOverlay is not null)
            MaskOverlay.Opacity = ShowOverlay.IsChecked == true ? 1 : 0;
        if (BoxOverlay is not null)
            BoxOverlay.Opacity = ShowOverlay.IsChecked == true ? 1 : 0;
    }

    private void ZoomWithWheel(object sender, MouseWheelEventArgs e)
    {
        if (Keyboard.Modifiers != ModifierKeys.Control || loadedImage is null)
            return;
        SetZoom(Scale.ScaleX * (e.Delta > 0 ? 1.25 : .8));
        e.Handled = true;
    }

    private void ZoomIn(object sender, RoutedEventArgs e) => SetZoom(Scale.ScaleX * 1.25);
    private void ZoomOut(object sender, RoutedEventArgs e) => SetZoom(Scale.ScaleX * .8);
    private void Fit(object sender, RoutedEventArgs e) => FitToViewport();

    private void FitToViewport()
    {
        if (loadedImage is not null && Viewport.ViewportWidth > 0 && Viewport.ViewportHeight > 0)
            SetZoom(Math.Min(1, Math.Min(Viewport.ViewportWidth / imageWidth, Viewport.ViewportHeight / imageHeight)));
    }

    private void SetZoom(double factor)
    {
        Scale.ScaleX = Scale.ScaleY = Math.Clamp(factor, .02, 16);
        BoxOverlay.DrawingScale = Scale.ScaleX;
    }

    private static string Text(JsonElement element, string property) =>
        element.GetProperty(property).GetString() ?? throw new InvalidDataException($"응답 필드가 비어 있습니다. {property}");
}
