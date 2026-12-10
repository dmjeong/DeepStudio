using System.ComponentModel;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using Path = System.IO.Path;

namespace DeepStudio.App;

public partial class AnnotationAssistWindow : Window
{
    private readonly Workspace workspace;
    private readonly MaskEditing editor;
    private readonly string project, split, image, revision;
    private readonly uint previewColor;
    private readonly List<(Point Point, int Sign)> points = [];
    private Point? dragStart, dragEnd;
    private int[]? box;
    private bool running;

    internal AnnotationAssistWindow(Workspace workspace, MaskEditing editor, BitmapSource original, string project,
        string split, string image, string revision, string className, Color color)
    {
        this.workspace = workspace;
        this.editor = editor;
        (this.project, this.split, this.image, this.revision) = (project, split, image, revision);
        previewColor = 0x99000000u | (uint)(color.R << 16 | color.G << 8 | color.B);
        InitializeComponent();
        Surface.Width = editor.Width;
        Surface.Height = editor.Height;
        Photo.Source = original;
        ClassName.Text = $"SAM2 라벨 보조 · {className}";
        Note.Text = "포함점이나 박스로 결함을 지정하고, 주변 배경에는 제외점을 찍으세요.";
        workspace.PropertyChanged += OnWorkspaceChanged;
        Closed += (_, _) => workspace.PropertyChanged -= OnWorkspaceChanged;
        UpdateButtons();
    }

    internal byte[]? Proposal { get; private set; }

    private Point SourcePoint(MouseEventArgs e)
    {
        var point = e.GetPosition(Surface);
        return new(Math.Clamp(Math.Floor(point.X), 0, editor.Width - 1),
            Math.Clamp(Math.Floor(point.Y), 0, editor.Height - 1));
    }

    private void PointDown(object sender, MouseButtonEventArgs e)
    {
        if (running)
            return;
        Point point = SourcePoint(e);
        if (RectangleMode.IsChecked == true)
        {
            if (!Surface.CaptureMouse())
                return;
            dragStart = dragEnd = point;
        }
        else
        {
            int sign = Positive.IsChecked == true ? 1 : 0;
            int existing = points.FindIndex(item => item.Point == point);
            if (existing < 0 && points.Count >= 128)
            {
                Note.Text = "포함점과 제외점은 합해서 최대 128개까지 사용할 수 있습니다.";
                return;
            }
            if (existing >= 0)
                points.RemoveAt(existing);
            points.Add((point, sign));
        }
        InvalidateProposal();
        Redraw();
    }

    private void BoxMove(object sender, MouseEventArgs e)
    {
        if (dragStart is null)
            return;
        dragEnd = SourcePoint(e);
        Redraw();
    }

    private void BoxUp(object sender, MouseButtonEventArgs e)
    {
        if (dragStart is not Point start)
            return;
        var end = SourcePoint(e);
        if (start.X != end.X && start.Y != end.Y)
            box = [(int)Math.Min(start.X, end.X), (int)Math.Min(start.Y, end.Y),
                (int)Math.Max(start.X, end.X), (int)Math.Max(start.Y, end.Y)];
        dragStart = dragEnd = null;
        Surface.ReleaseMouseCapture();
        Redraw();
        UpdateButtons();
    }

    private void CaptureLost(object sender, MouseEventArgs e)
    {
        dragStart = dragEnd = null;
        Redraw();
        UpdateButtons();
    }

    private void ClearPrompts(object sender, RoutedEventArgs e)
    {
        points.Clear();
        box = null;
        InvalidateProposal();
        Redraw();
    }

    private void ChangeSettings(object sender, SelectionChangedEventArgs e)
    {
        if (ApplyButton is not null)
            InvalidateProposal();
    }

    private void InvalidateProposal()
    {
        Proposal = null;
        Preview.Source = null;
        Note.Text = $"포함점 {points.Count(item => item.Sign == 1)}개 · 제외점 {points.Count(item => item.Sign == 0)}개";
        UpdateButtons();
    }

    private void Redraw()
    {
        Marks.Children.Clear();
        double dot = Math.Max(4, Math.Max(editor.Width, editor.Height) / 120d);
        foreach (var point in points)
        {
            var mark = new Ellipse { Width = dot, Height = dot, Stroke = Brushes.White, StrokeThickness = dot / 7,
                Fill = point.Sign == 1 ? Brushes.Green : Brushes.Crimson };
            Canvas.SetLeft(mark, point.Point.X - dot / 2);
            Canvas.SetTop(mark, point.Point.Y - dot / 2);
            Marks.Children.Add(mark);
        }
        if (dragStart is Point start && dragEnd is Point end)
            DrawBox(start.X, start.Y, end.X, end.Y, dot / 5);
        else if (box is [int x0, int y0, int x1, int y1])
            DrawBox(x0, y0, x1, y1, dot / 5);
    }

    private void DrawBox(double x0, double y0, double x1, double y1, double thickness)
    {
        var rectangle = new Rectangle { Width = Math.Abs(x1 - x0), Height = Math.Abs(y1 - y0),
            Stroke = Brushes.Gold, StrokeThickness = thickness };
        Canvas.SetLeft(rectangle, Math.Min(x0, x1));
        Canvas.SetTop(rectangle, Math.Min(y0, y1));
        Marks.Children.Add(rectangle);
    }

    private async void RunPreview(object sender, RoutedEventArgs e)
    {
        if (!PreviewButton.IsEnabled)
            return;
        InvalidateProposal();
        running = true;
        UpdateButtons();
        Note.Text = "SAM2 모델을 열고 원본 이미지에서 후보를 찾는 중입니다.";
        try
        {
            object request = new
            {
                kind = "annotation_assist", project_path = project, split, image, annotation_revision = revision,
                points = points.Select(item => new { x = (int)item.Point.X, y = (int)item.Point.Y, label = item.Sign }).ToArray(),
                box, model_id = Model.SelectedValue, device = Device.SelectedValue, threads = 4,
            };
            var job = await workspace.RunWorkspaceJobAsync(request, "SAM2 정답 후보 계산 중");
            var result = job.Output;
            if (result.GetProperty("width").GetInt32() != editor.Width || result.GetProperty("height").GetInt32() != editor.Height ||
                result.GetProperty("annotation_revision").GetString() != revision ||
                !string.Equals(result.GetProperty("image").GetString(), image, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("보조 결과의 원본 이미지 또는 정답 버전이 다릅니다.");
            var predicted = ReadMask(result.GetProperty("mask_path").GetString());
            byte[] allowed = editor.BackgroundProposal(predicted);
            int eligible = allowed.Count(value => value == 255);
            var pixels = Array.ConvertAll(allowed, value => value == 255 ? previewColor : 0u);
            Preview.Source = BitmapSource.Create(editor.Width, editor.Height, 96, 96, PixelFormats.Bgra32, null, pixels,
                checked(editor.Width * 4));
            Proposal = eligible == 0 ? null : allowed;
            Note.Text = $"후보 {result.GetProperty("foreground_pixels").GetInt32():N0}px · 적용 가능한 배경 {eligible:N0}px";
        }
        catch (Exception error) { Note.Text = error.Message; }
        finally
        {
            running = false;
            UpdateButtons();
        }
    }

    private byte[] ReadMask(string? path)
    {
        if (path is null || !Path.IsPathFullyQualified(path))
            throw new InvalidDataException("보조 마스크 파일 위치가 없습니다.");
        using var stream = File.OpenRead(path);
        BitmapSource frame = new PngBitmapDecoder(stream, BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnLoad).Frames[0];
        if (frame.PixelWidth != editor.Width || frame.PixelHeight != editor.Height || frame.Format != PixelFormats.Gray8)
            throw new InvalidDataException("보조 마스크는 원본 크기의 8비트 회색 PNG여야 합니다.");
        var data = new byte[checked(editor.Width * editor.Height)];
        frame.CopyPixels(data, editor.Width, 0);
        return data;
    }

    private void UpdateButtons()
    {
        bool picking = dragStart is not null;
        PreviewButton.IsEnabled = !running && !picking && (box is not null || points.Any(point => point.Sign == 1));
        CancelJobButton.IsEnabled = running && workspace.CanCancel;
        ApplyButton.IsEnabled = !running && !picking && Proposal is not null;
        ClearButton.IsEnabled = Model.IsEnabled = Device.IsEnabled = !running;
    }

    private void OnWorkspaceChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName == nameof(Workspace.CanCancel))
            UpdateButtons();
    }

    private async void CancelJob(object sender, RoutedEventArgs e) => await workspace.CancelAsync();

    private void ApplyPreview(object sender, RoutedEventArgs e)
    {
        if (ApplyButton.IsEnabled)
            DialogResult = true;
    }

    protected override void OnClosing(CancelEventArgs e)
    {
        if (running)
        {
            e.Cancel = true;
            Note.Text = "작업 중지를 누르거나 현재 계산이 끝난 뒤 닫으세요.";
        }
        base.OnClosing(e);
    }
}
