using System.Windows;
using System.Windows.Input;
using System.Windows.Media;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private (int X, int Y)? pointerPixel;

    private void InitializeBrushPreview()
    {
        Canvas.MouseEnter += (_, _) => RefreshBrushPreview();
        Canvas.AddHandler(Mouse.MouseMoveEvent, new MouseEventHandler((_, _) => RefreshBrushPreview()), handledEventsToo: true);
        Canvas.MouseLeave += (_, _) => ClearPointer();
        Canvas.Unloaded += (_, _) => ClearPointer();
        Viewport.ScrollChanged += (_, _) => RefreshBrushPreview();
        Viewport.GotMouseCapture += (_, _) => RefreshBrushPreview();
        Viewport.LostMouseCapture += (_, _) => RefreshBrushPreview();
        PreviewKeyDown += (_, _) => RefreshBrushPreview();
        PreviewKeyUp += (_, _) => RefreshBrushPreview();

        // MaskToolChanged already calls UpdateControls when switching tools.
        BrushRadius.ValueChanged += (_, _) => RefreshBrushPreview();
        BrushTip.SelectionChanged += (_, _) => RefreshBrushPreview();
        EraseScope.SelectionChanged += (_, _) => RefreshBrushPreview();
        Classes.SelectionChanged += (_, _) => RefreshBrushPreview();
    }

    private void RefreshBrushPreview()
    {
        if (BrushPreview is null || PointerPosition is null)
            return;
        if (loadedImage is null || !Canvas.IsVisible || !Canvas.IsMouseOver || panButton is not null || Viewport.IsMouseCaptured)
        {
            ClearPointer();
            return;
        }

        // Capture keeps IsMouseOver true even outside the visible part of a zoomed image.
        var point = Mouse.GetPosition(Canvas);
        if (point.X < 0 || point.X >= imageWidth || point.Y < 0 || point.Y >= imageHeight ||
            Canvas.IsMouseCaptured && !new Rect(0, 0, Viewport.ViewportWidth, Viewport.ViewportHeight).Contains(Mouse.GetPosition(Viewport)))
        {
            ClearPointer();
            return;
        }
        int x = (int)point.X, y = (int)point.Y;
        if (pointerPixel != (x, y))
        {
            pointerPixel = (x, y);
            PointerPosition.Text = $"X {x}   Y {y}";
        }

        bool erasing = EraseTool.IsChecked == true;
        var label = Classes.SelectedItem as Label;
        if (!IsLabeling || mask is null || gridPickMask is not null || loading || WorkspaceBusy() || (!erasing && BrushTool.IsChecked != true) ||
            (label is null && (!erasing || EraseScope.SelectedIndex == 1)) ||
            (!stroking && (Keyboard.IsKeyDown(Key.Space) || ShortcutPanPressed())))
        {
            HideBrushPreview();
            return;
        }
        BrushPreview.Show(x, y, (int)BrushRadius.Value, BrushTip.SelectedIndex == 1,
            erasing ? null : label!.Swatch.Color, Scale.ScaleX);
        if (Canvas.Cursor != Cursors.None)
            Canvas.Cursor = Cursors.None;
    }

    private void HideBrushPreview()
    {
        BrushPreview.Hide();
        if (Canvas.Cursor == Cursors.None)
            Canvas.ClearValue(CursorProperty);
    }

    private void ClearPointer()
    {
        if (pointerPixel is null)
            return;
        pointerPixel = null;
        PointerPosition.Text = "";
        HideBrushPreview();
    }
}

public sealed class BrushPreviewView : FrameworkElement
{
    private readonly DrawingVisual tip = new() { Opacity = 0 };
    private (int Radius, bool Square, Color? Tint, double Scale) appearance;

    public BrushPreviewView() => AddVisualChild(tip);

    protected override int VisualChildrenCount => 1;
    protected override Visual GetVisualChild(int index) => index == 0 ? tip : throw new ArgumentOutOfRangeException(nameof(index));

    internal void Hide() => tip.Opacity = 0;

    internal void Show(int x, int y, int radius, bool square, Color? tint, double scale)
    {
        // Moving the pointer only translates retained drawing commands. No mask or bitmap edits.
        if (appearance != (radius, square, tint, scale))
        {
            appearance = (radius, square, tint, scale);
            DrawTip(radius, square, tint, scale);
        }
        tip.Offset = new(x + .5, y + .5);
        tip.Opacity = 1;
    }

    private void DrawTip(int radius, bool square, Color? tint, double scale)
    {
        var footprint = CreateFootprint(radius, square);
        var shadow = new Pen(Brushes.Black, 2.6 / scale) { LineJoin = PenLineJoin.Round };
        var edge = new Pen(Brushes.White, 1.2 / scale) { LineJoin = PenLineJoin.Round };
        var fill = tint is Color color ? new SolidColorBrush(color) { Opacity = .22 } : null;
        using var drawing = tip.RenderOpen();
        drawing.DrawGeometry(fill, shadow, footprint);
        drawing.DrawGeometry(null, edge, footprint);

        // At low zoom leave the footprint at its true size and place locator ticks outside it.
        double extent = (radius + .5) * scale;
        if (extent < 7)
        {
            double gap = Math.Max(3, extent + 1.5);
            Mark(-gap - 4, 0, -gap, 0);
            Mark(gap, 0, gap + 4, 0);
            if (tint.HasValue)
            {
                Mark(0, -gap - 4, 0, -gap);
                Mark(0, gap, 0, gap + 4);
            }
        }
        else
        {
            Mark(-3, 0, 3, 0);
            if (tint.HasValue)
                Mark(0, -3, 0, 3);
        }

        void Mark(double x1, double y1, double x2, double y2)
        {
            Point start = new(x1 / scale, y1 / scale), end = new(x2 / scale, y2 / scale);
            drawing.DrawLine(shadow, start, end);
            drawing.DrawLine(edge, start, end);
        }
    }

    private static Geometry CreateFootprint(int radius, bool square)
    {
        double half = radius + .5;
        if (square)
            return new RectangleGeometry(new Rect(-half, -half, 2 * half, 2 * half));

        // Match MaskEditing.BeginStroke's inclusive row spans. Trace the right edge down
        // and rotate it 180 degrees for the left edge, forming a single closed outline.
        var geometry = new StreamGeometry();
        using (var path = geometry.Open())
        {
            path.BeginFigure(new(-.5, -half), isFilled: true, isClosed: true);
            for (int sign = 1; sign >= -1; sign -= 2)
            for (int row = -radius; row <= radius; row++)
            {
                double x = sign * ((int)Math.Sqrt((long)radius * radius - (long)row * row) + .5);
                path.LineTo(new(x, sign * (row - .5)), true, false);
                path.LineTo(new(x, sign * (row + .5)), true, false);
            }
        }
        geometry.Freeze();
        return geometry;
    }

    internal static void VerifyFootprints()
    {
        foreach (int radius in new[] { 0, 1, 7 })
        foreach (bool square in new[] { false, true })
        {
            int center = radius + 1, size = center * 2 + 1;
            var sample = new MaskEditing(size, size, new byte[size * size]);
            sample.BeginStroke(center, center, radius, 1, square);
            var footprint = CreateFootprint(radius, square);
            for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                if (footprint.FillContains(new Point(x - center, y - center)) != (sample.Pixels.Span[y * size + x] == 1))
                    throw new InvalidOperationException("브러시 미리보기와 실제로 칠한 픽셀이 다릅니다.");
        }
    }
}
