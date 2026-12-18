using System.Globalization;
using System.Windows;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;

namespace DeepStudio.App;

internal sealed record AnalysisCurve(string Label, Brush Color, int Best, IReadOnlyList<(int Epoch, double Value)> Points, bool Dashed = false);

public sealed class RunComparisonChart : FrameworkElement
{
    private sealed record Series(AnalysisCurve Curve, SortedDictionary<int, double> Values);

    private readonly DrawingVisual hover = new();
    private Series[] series = [];
    private int[] epochs = [];
    private Rect plot = Rect.Empty;
    private double low, high, scale;
    private int? hoveredEpoch;

    public RunComparisonChart()
    {
        ClipToBounds = true;
        AddVisualChild(hover);
    }

    protected override int VisualChildrenCount => 1;
    protected override Visual GetVisualChild(int index) => index == 0 ? hover : throw new ArgumentOutOfRangeException(nameof(index));
    internal int SeriesCount => series.Count(run => run.Values.Count > 0);

    internal void SetCurves(IReadOnlyList<AnalysisCurve> curves)
    {
        series = curves.Select(curve =>
        {
            var values = new SortedDictionary<int, double>();
            foreach (var (epoch, value) in curve.Points)
                if (epoch >= 0 && double.IsFinite(value))
                    values[epoch] = value;
            return new Series(curve, values);
        }).ToArray();
        epochs = series.SelectMany(run => run.Values.Keys).Distinct().Order().ToArray();
        plot = Rect.Empty;
        ShowEpoch(null);
        InvalidateVisual();
    }

    private FormattedText Label(string caption, Brush color, bool bold = false)
    {
        var font = new Typeface(TextElement.GetFontFamily(this), FontStyles.Normal,
            bold ? FontWeights.SemiBold : FontWeights.Normal, FontStretches.Normal);
        return new(caption, CultureInfo.CurrentCulture, FlowDirection.LeftToRight, font,
            12, color, VisualTreeHelper.GetDpi(this).PixelsPerDip);
    }

    private double X(int epoch) => epochs.Length == 1 ? plot.Left + plot.Width / 2 :
        plot.Left + plot.Width * (epoch - epochs[0]) / (epochs[^1] - epochs[0]);

    private double Y(double value) => plot.Top + plot.Height * (high - value / scale) / (high - low);

    protected override void OnRender(DrawingContext drawing)
    {
        base.OnRender(drawing);
        plot = Rect.Empty;
        ShowEpoch(null);
        drawing.DrawRectangle(Brushes.White, null, new Rect(RenderSize));
        if (ActualWidth < 100 || ActualHeight < 65) return;

        var muted = (Brush)FindResource("TextSecondary");
        if (epochs.Length == 0)
        {
            var note = Label("표시할 에폭별 기록이 없습니다.", muted);
            drawing.DrawText(note, new((ActualWidth - note.Width) / 2, (ActualHeight - note.Height) / 2));
            return;
        }

        var measured = series.SelectMany(run => run.Values.Values);
        low = measured.Min();
        high = measured.Max();
        // Scale before computing the span so even large, signed values stay finite.
        scale = Math.Max(Math.Abs(low), Math.Abs(high));
        if (scale == 0) scale = high = 1;
        low /= scale;
        high /= scale;
        if (high - low < .0001)
        {
            double limit = double.MaxValue / scale;
            low = Math.Max(-limit, low - .005);
            high = Math.Min(limit, high + .005);
        }

        int rows = Math.Clamp((int)((ActualHeight - 34) / 34), 2, 5);
        var ticks = Enumerable.Range(0, rows + 1).Select(i =>
        {
            double value = i == rows ? low : high - (high - low) * i / rows;
            return Label((value * scale).ToString("G5"), muted);
        }).ToArray();
        var axisName = Label("에폭", muted);
        double epochWidth = Label(epochs[^1].ToString(), muted).Width;
        double left = Math.Max(ticks.Max(t => t.Width), axisName.Width + epochWidth / 2) + 11;
        double right = ActualWidth - Math.Max(epochWidth / 2 + 3, 9);
        if (right <= left) return;
        plot = new(left, 12, right - left, ActualHeight - 40);
        var guide = new Pen((Brush)FindResource("Divider"), 1);
        for (int i = 0; i < ticks.Length; ++i)
        {
            double y = plot.Top + i * plot.Height / rows;
            drawing.DrawLine(guide, new(plot.Left, y), new(plot.Right, y));
            drawing.DrawText(ticks[i], new(plot.Left - ticks[i].Width - 10, y - ticks[i].Height / 2));
        }
        drawing.DrawText(axisName, new(0, plot.Bottom + 8));
        int span = epochs[^1] - epochs[0];
        int columns = Math.Min(span, Math.Max(1, (int)(plot.Width / (epochWidth + 48))));
        for (int i = 0; i <= columns; ++i)
        {
            int epoch = epochs[0] + (int)Math.Round((double)span * i / Math.Max(columns, 1));
            double x = X(epoch);
            var tick = Label(epoch.ToString(), muted);
            drawing.DrawLine(guide, new(x, plot.Bottom), new(x, plot.Bottom + 4));
            drawing.DrawText(tick, new(x - tick.Width / 2, plot.Bottom + 8));
        }

        foreach (var run in series)
            DrawCurve(drawing, run);
        if (IsMouseOver)
            Track(Mouse.GetPosition(this));
    }

    private void DrawCurve(DrawingContext drawing, Series run)
    {
        if (run.Values.Count == 0) return;
        int lastEpoch = run.Values.Keys.Last();
        var path = new StreamGeometry();
        var markers = new List<Point>();
        using (var line = path.Open())
        {
            int previous = -2;
            foreach (var (epoch, value) in run.Values)
            {
                var point = new Point(X(epoch), Y(value));
                // Never imply measurements between two interrupted stretches of training.
                if (epoch - 1 == previous)
                    line.LineTo(point, true, true);
                else
                    line.BeginFigure(point, false, false);
                if (run.Values.Count <= 24 || epoch - 1 != previous || epoch == lastEpoch)
                    markers.Add(point);
                previous = epoch;
            }
        }
        path.Freeze();
        var pen = new Pen(run.Curve.Color, 2) { LineJoin = PenLineJoin.Round };
        if (run.Curve.Dashed) pen.DashStyle = DashStyles.Dash;
        drawing.DrawGeometry(null, pen, path);
        var rim = new Pen(Brushes.White, 1);
        foreach (var point in markers)
            drawing.DrawEllipse(run.Curve.Color, rim, point, 3.3, 3.3);
        if (run.Values.TryGetValue(run.Curve.Best, out var best))
        {
            var point = new Point(X(run.Curve.Best), Y(best));
            drawing.DrawEllipse(Brushes.White, new Pen(run.Curve.Color, 2), point, 5, 5);
            drawing.DrawEllipse(run.Curve.Color, null, point, 2, 2);
        }
    }

    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        Track(e.GetPosition(this));
    }

    protected override void OnMouseLeave(MouseEventArgs e)
    {
        base.OnMouseLeave(e);
        ShowEpoch(null);
    }

    private void Track(Point position)
    {
        if (plot.IsEmpty || position.X < plot.Left - 6 || position.X > plot.Right + 6)
        {
            ShowEpoch(null);
            return;
        }
        // Snap to the nearest recorded epoch, including resumed or irregular runs.
        double at = epochs[0] + (position.X - plot.Left) / plot.Width * (epochs[^1] - epochs[0]);
        int index = Array.BinarySearch(epochs, (int)Math.Clamp(Math.Round(at), epochs[0], epochs[^1]));
        if (index < 0)
        {
            index = ~index;
            if (at - epochs[index - 1] <= epochs[index] - at) index--;
        }
        ShowEpoch(epochs[index]);
    }

    // Repaint only the cursor and its readout while the mouse moves.
    private void ShowEpoch(int? selection)
    {
        if (hoveredEpoch == selection) return;
        hoveredEpoch = selection;
        using var drawing = hover.RenderOpen();
        if (selection is not int epoch) return;
        double x = X(epoch);
        drawing.DrawLine(new Pen((Brush)FindResource("TextSecondary"), 1) { DashStyle = DashStyles.Dash },
            new(x, plot.Top), new(x, plot.Bottom));
        foreach (var run in series)
            if (run.Values.TryGetValue(epoch, out var value))
                drawing.DrawEllipse(run.Curve.Color, new Pen(Brushes.White, 1.5), new(x, Y(value)), 4.5, 4.5);

        double width = Math.Min(255, ActualWidth / 2 - 15);
        double lineHeight = Math.Min(20, (ActualHeight - 10) / (series.Length + 1));
        if (width < 135 || lineHeight < 14) return;
        double start = x > ActualWidth / 2 ? x - width - 12 : x + 12;
        double height = lineHeight * (series.Length + 1) + 10;
        var panel = new Rect(start, Math.Min(plot.Top, ActualHeight - height), width, height);
        drawing.DrawRoundedRectangle((Brush)FindResource("ShellBackground"), null, panel, 7, 7);
        double y = panel.Top + 5 + lineHeight / 2;
        var header = Label($"에폭 {epoch}", Brushes.White, true);
        drawing.DrawText(header, new(start + 10, y - header.Height / 2));
        foreach (var run in series)
        {
            y += lineHeight;
            var value = Label(run.Values.TryGetValue(epoch, out var measured) ? measured.ToString("G6") : "—", Brushes.White, true);
            var name = Label(run.Curve.Label, Brushes.White);
            name.MaxTextWidth = Math.Max(1, width - 43 - value.Width);
            name.MaxLineCount = 1;
            name.Trimming = TextTrimming.CharacterEllipsis;
            drawing.DrawEllipse(run.Curve.Color, new Pen(Brushes.White, 1), new(start + 13, y), 4, 4);
            drawing.DrawText(name, new(start + 24, y - name.Height / 2));
            drawing.DrawText(value, new(panel.Right - 11 - value.Width, y - value.Height / 2));
        }
    }
}
