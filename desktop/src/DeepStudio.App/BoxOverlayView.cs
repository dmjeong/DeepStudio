using System.Collections.Immutable;
using System.Windows;
using System.Windows.Media;

namespace DeepStudio.App;

public sealed class BoxOverlayView : FrameworkElement
{
    private ImmutableArray<BoxLabel> labels = [];
    private int selected = -1;
    private BoxLabel? draft;
    private int replaced = -1;
    private ImmutableArray<BoxPoint> guides = [];
    private IReadOnlyDictionary<int, Brush> colors = new Dictionary<int, Brush>();
    private double drawingScale = 1;

    internal double DrawingScale
    {
        set
        {
            drawingScale = value;
            InvalidateVisual();
        }
    }

    internal void Show(ImmutableArray<BoxLabel> values, int highlighted, BoxLabel? preview, int replacedIndex,
        ImmutableArray<BoxPoint> points, IReadOnlyDictionary<int, Brush> swatches)
    {
        labels = values;
        selected = highlighted;
        draft = preview;
        replaced = replacedIndex;
        guides = points;
        colors = swatches;
        InvalidateVisual();
    }

    protected override void OnRender(DrawingContext drawing)
    {
        base.OnRender(drawing);
        if (ActualWidth <= 0 || ActualHeight <= 0)
            return;
        drawing.PushClip(new RectangleGeometry(new Rect(RenderSize)));
        for (int i = 0; i < labels.Length; i++)
        {
            if (i != replaced)
                DrawLabel(drawing, labels[i], i == selected);
        }
        if (draft is not null)
            DrawLabel(drawing, draft, true);
        if (guides.Length > 0)
        {
            var pen = new Pen(Brushes.White, 1.5 / drawingScale) { DashStyle = DashStyles.Dash };
            for (int i = 1; i < guides.Length; i++)
                drawing.DrawLine(pen, ToPixels(guides[i - 1]), ToPixels(guides[i]));
            drawing.DrawEllipse(Brushes.White, null, ToPixels(guides[0]), 2 / drawingScale, 2 / drawingScale);
        }
        drawing.Pop();
    }

    private void DrawLabel(DrawingContext drawing, BoxLabel value, bool highlight)
    {
        var pixels = value.Corners.Select(ToPixels).ToArray();
        var geometry = new StreamGeometry();
        using (var context = geometry.Open())
        {
            context.BeginFigure(pixels[0], isFilled: highlight, isClosed: true);
            context.PolyLineTo(pixels[1..], isStroked: true, isSmoothJoin: false);
        }
        geometry.Freeze();
        var color = colors.TryGetValue(value.ClassId, out var swatch) ? swatch : Brushes.Cyan;
        drawing.DrawGeometry(null, new Pen(Brushes.Black, (highlight ? 4 : 2.5) / drawingScale), geometry);
        drawing.DrawGeometry(null, new Pen(color, (highlight ? 2.5 : 1.5) / drawingScale), geometry);
        if (!highlight)
            return;
        var radius = 2.5 / drawingScale;
        foreach (var point in pixels)
            drawing.DrawEllipse(Brushes.White, new Pen(color, 1 / drawingScale), point, radius, radius);
    }

    private Point ToPixels(BoxPoint point) => new(point.X * ActualWidth, point.Y * ActualHeight);
}
