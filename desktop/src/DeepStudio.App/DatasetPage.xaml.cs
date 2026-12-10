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
    private sealed record DatasetImage(string Path, string Name, bool Annotated)
    {
        public string Caption => Annotated ? $"{Name} · 정답" : Name;
    }

    private sealed record Label(byte Id, string Name, SolidColorBrush Swatch);
    private readonly ObservableCollection<DatasetImage> source = [];
    private readonly uint[] colors = new uint[256];
    private Workspace? workspace;
    private MaskEditing? mask;
    private DatasetImage? loadedImage;
    private WriteableBitmap? overlay;
    private string revision = "";
    private string loadedProject = "";
    private string loadedSplit = "";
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
            if (e.PropertyName == nameof(Workspace.IsBusy))
                UpdateControls();
        };
    }

    internal void ResetDocument()
    {
        loadedProject = "";
        loadedSplit = "";
        ClearMask();
        source.Clear();
        loadedProject = "";
        UpdateControls();
    }

    internal bool IsDirty => mask?.IsDirty == true || stroking;

    internal async Task ActivateAsync()
    {
        if (workspace?.ProjectPath != loadedProject && !IsDirty)
            await ReadImagesAsync(false);
    }

    internal bool CanLeaveImage() => !loading && (!IsDirty ||
        MessageBox.Show(Window.GetWindow(this), "저장하지 않은 라벨 편집을 버릴까요?", "분할 라벨링", MessageBoxButton.YesNo,
            MessageBoxImage.Question, MessageBoxResult.No) == MessageBoxResult.Yes);

    internal async Task VerifyEditorAsync()
    {
        await ActivateAsync();
        await ReadMaskAsync(source.First());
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
        Undo(this, new RoutedEventArgs());
        if (edited.Pixels.Span[where] != 1)
            throw new InvalidDataException("지우개 되돌리기 결과가 다릅니다.");
        Redo(this, new RoutedEventArgs());
        if (edited.Pixels.Span[where] != 0)
            throw new InvalidDataException("지우개 다시 적용 결과가 다릅니다.");

        var expected = edited.Pixels.ToArray();
        var image = loadedImage ?? throw new InvalidDataException("선택한 영상이 없습니다.");
        await SaveMaskAsync();
        if (edited.IsDirty)
            throw new InvalidDataException(Note.Text);
        await ReadMaskAsync(image);
        if (mask is null || !mask.Pixels.Span.SequenceEqual(expected))
            throw new InvalidDataException("저장하고 다시 연 마스크가 편집 픽셀과 다릅니다.");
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
            await workspace.ImportSegmentationImagesAsync(split, paths);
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

    private async Task ReadImagesAsync(bool append)
    {
        if (workspace is null || loading || Split.SelectedValue is not string split)
            return;
        string project = workspace.ProjectPath;
        if (string.IsNullOrWhiteSpace(project))
        {
            ClearMask();
            source.Clear();
            Note.Text = "분할 프로젝트를 먼저 여세요.";
            return;
        }

        SetLoading(true);
        try
        {
            var list = await workspace.RequestAsync("dataset_list", new
            {
                project_path = project, split, offset = append ? source.Count : 0, limit = 200
            });
            if (!append)
            {
                source.Clear();
                ClearMask();
                Array.Clear(colors);
                colors[255] = 0x74808080;
                Classes.ItemsSource = list.GetProperty("classes").EnumerateArray().Select(row =>
                {
                    byte id = row.GetProperty("id").GetByte();
                    var rgb = row.GetProperty("rgb");
                    var color = Color.FromRgb(rgb[0].GetByte(), rgb[1].GetByte(), rgb[2].GetByte());
                    colors[id] = 0x90000000u | (uint)(color.R << 16 | color.G << 8 | color.B);
                    return new Label(id, Text(row, "name"), new SolidColorBrush(color));
                }).ToArray();
                Classes.SelectedIndex = 0;
                loadedProject = project;
                loadedSplit = split;
            }
            foreach (var row in list.GetProperty("images").EnumerateArray())
                source.Add(new(Text(row, "path"), Text(row, "name"), row.GetProperty("annotated").GetBoolean()));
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
        await ReadMaskAsync(image);
    }

    private async Task ReadMaskAsync(DatasetImage image)
    {
        if (workspace is null)
            return;
        SetLoading(true);
        try
        {
            var record = await workspace.RequestAsync("mask_open", new { project_path = loadedProject, split = loadedSplit, path = image.Path });
            var photo = new BitmapImage();
            photo.BeginInit();
            photo.CacheOption = BitmapCacheOption.OnLoad;
            photo.UriSource = new Uri(image.Path, UriKind.Absolute);
            photo.EndInit();
            int width = record.GetProperty("width").GetInt32();
            int height = record.GetProperty("height").GetInt32();
            if (photo.PixelWidth != width || photo.PixelHeight != height)
                throw new InvalidDataException("원본 이미지와 마스크의 크기가 다릅니다.");

            mask = new(width, height, Convert.FromBase64String(Text(record, "indices_b64")));
            revision = Text(record, "revision");
            loadedImage = image;
            overlay = new(width, height, 96, 96, PixelFormats.Bgra32, null);
            Canvas.Width = width;
            Canvas.Height = height;
            ImageSource.Source = photo;
            MaskOverlay.Source = overlay;
            Render(0, 0, width, height);
            FitToViewport();
            Note.Text = $"{image.Name} · {width} × {height} px";
        }
        catch (Exception error)
        {
            ClearMask();
            Note.Text = error.Message;
        }
        finally { SetLoading(false); }
    }

    private async Task SaveMaskAsync()
    {
        if (workspace is null || loadedImage is null || mask is null || loading || stroking || WorkspaceBusy() || !mask.IsDirty)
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
            Note.Text = $"{loadedImage.Name} 정답을 저장했습니다.";
        }
        catch (Exception error) { Note.Text = error.Message; }
        finally { SetLoading(false); }
    }

    private async void Save(object sender, RoutedEventArgs e) => await SaveMaskAsync();

    private void BeginStroke(object sender, MouseButtonEventArgs e)
    {
        if (mask is null || loading || WorkspaceBusy() || (EraseTool.IsChecked != true && Classes.SelectedItem is not Label))
            return;
        var point = e.GetPosition(Canvas);
        if (point.X < 0 || point.Y < 0 || point.X >= mask.Width || point.Y >= mask.Height)
            return;
        if (!Canvas.CaptureMouse())
            return;
        byte id = EraseTool.IsChecked == true ? (byte)0 : ((Label)Classes.SelectedItem).Id;
        Canvas.Focus();
        mask.BeginStroke((int)point.X, (int)point.Y, (int)BrushRadius.Value, id);
        stroking = true;
        RenderChanges();
        e.Handled = true;
    }

    private void ContinueStroke(object sender, MouseEventArgs e)
    {
        if (!stroking || mask is null)
            return;
        var point = e.GetPosition(Canvas);
        mask.ContinueStroke((int)point.X, (int)point.Y);
        RenderChanges();
    }

    private void EndStroke(object sender, MouseButtonEventArgs e)
    {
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
        mask = null;
        loadedImage = null;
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
        UndoButton.IsEnabled = !loading && mask?.CanUndo == true;
        RedoButton.IsEnabled = !loading && mask?.CanRedo == true;
        SaveButton.IsEnabled = !loading && !WorkspaceBusy() && mask?.IsDirty == true;
        ImportButton.IsEnabled = !loading && !WorkspaceBusy() && workspace?.IsSegmentationProject == true;
    }

    private void Undo(object sender, RoutedEventArgs e)
    {
        if (!loading && mask?.Undo() == true)
            RenderChanges();
        UpdateControls();
    }

    private void Redo(object sender, RoutedEventArgs e)
    {
        if (!loading && mask?.Redo() == true)
            RenderChanges();
        UpdateControls();
    }

    private async void CanvasKey(object sender, KeyEventArgs e)
    {
        if (Keyboard.Modifiers != ModifierKeys.Control || loading || stroking)
            return;
        if (e.Key == Key.Z) Undo(sender, e);
        else if (e.Key == Key.Y) Redo(sender, e);
        else if (e.Key == Key.S) await SaveMaskAsync();
        else return;
        e.Handled = true;
    }

    private void ToggleOverlay(object sender, RoutedEventArgs e)
    {
        if (MaskOverlay is not null)
            MaskOverlay.Opacity = ShowOverlay.IsChecked == true ? 1 : 0;
    }

    private void ZoomWithWheel(object sender, MouseWheelEventArgs e)
    {
        if (Keyboard.Modifiers != ModifierKeys.Control || mask is null)
            return;
        SetZoom(Scale.ScaleX * (e.Delta > 0 ? 1.25 : .8));
        e.Handled = true;
    }

    private void ZoomIn(object sender, RoutedEventArgs e) => SetZoom(Scale.ScaleX * 1.25);
    private void ZoomOut(object sender, RoutedEventArgs e) => SetZoom(Scale.ScaleX * .8);
    private void Fit(object sender, RoutedEventArgs e) => FitToViewport();

    private void FitToViewport()
    {
        if (mask is not null)
            SetZoom(Math.Min(1, Math.Min(Viewport.ViewportWidth / mask.Width, Viewport.ViewportHeight / mask.Height)));
    }

    private void SetZoom(double factor)
    {
        Scale.ScaleX = Scale.ScaleY = Math.Clamp(factor, .02, 16);
    }

    private static string Text(JsonElement element, string property) =>
        element.GetProperty(property).GetString() ?? throw new InvalidDataException($"응답 필드가 비어 있습니다. {property}");
}
