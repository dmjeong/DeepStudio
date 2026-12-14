using System.ComponentModel;
using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Media;

namespace DeepStudio.App;

public partial class TrainingDashboard : UserControl
{
    public TrainingDashboard() => InitializeComponent();
}

public sealed class TrainingLossChart : FrameworkElement
{
    public TrainingLossChart()
    {
        DataContextChanged += (_, args) =>
        {
            if (args.OldValue is TrainingDashboardState oldState)
                PropertyChangedEventManager.RemoveHandler(oldState, OnStateChanged, "");
            if (args.NewValue is TrainingDashboardState newState)
                PropertyChangedEventManager.AddHandler(newState, OnStateChanged, "");
            InvalidateVisual();
        };
    }

    private void OnStateChanged(object? sender, PropertyChangedEventArgs args)
    {
        // Latest is notified once after each event, including corrections and bulk history restores.
        if (args.PropertyName is nameof(TrainingDashboardState.Latest) or nameof(TrainingDashboardState.BestEpoch))
            InvalidateVisual();
    }

    protected override void OnRender(DrawingContext drawing)
    {
        base.OnRender(drawing);
        if (DataContext is not TrainingDashboardState state || state.Epochs.Count == 0)
            return;

        var rows = state.Epochs; // Newest first, with absolute epoch numbers for resumed runs.
        double low = double.PositiveInfinity, high = double.NegativeInfinity;
        foreach (var row in rows)
        {
            Include(row.TrainLoss);
            Include(row.ValLoss);
        }
        void Include(double? loss)
        {
            if (loss is not double value)
                return;
            low = Math.Min(low, value);
            high = Math.Max(high, value);
        }
        if (low > high)
            return;

        var accent = (Brush)FindResource("Accent");
        var muted = (Brush)FindResource("TextSecondary");
        var guide = new Pen((Brush)FindResource("Divider"), 1);
        var typeface = new Typeface(TextElement.GetFontFamily(this), FontStyles.Normal, FontWeights.Normal, FontStretches.Normal);
        double dpi = VisualTreeHelper.GetDpi(this).PixelsPerDip;
        FormattedText Label(string caption, Brush? brush = null) =>
            new(caption, CultureInfo.CurrentCulture, FlowDirection.LeftToRight, typeface, 12.5, brush ?? muted, dpi);

        // Normalize before subtracting to keep the range finite even for extreme loss values.
        double scale = Math.Max(Math.Abs(low), Math.Abs(high));
        if (scale == 0)
            scale = high = 1;
        low /= scale;
        high /= scale;
        if (high - low < .005)
        {
            double limit = double.MaxValue / scale;
            low = Math.Max(-limit, low - .05);
            high = Math.Min(limit, high + .05);
        }
        const int intervals = 4;
        var ticks = Enumerable.Range(0, intervals + 1)
            .Select(i => Label(((high - (high - low) * i / intervals) * scale).ToString("G4")))
            .ToArray();
        int first = rows[^1].Epoch, last = rows[0].Epoch;
        double epochWidth = Math.Max(Label(first.ToString()).Width, Label(last.ToString()).Width);
        double left = Math.Max(ticks.Max(label => label.Width), Label("에폭").Width) + 12 + epochWidth / 2;
        double right = ActualWidth - epochWidth / 2 - 6;
        const double top = 23;
        double bottom = ActualHeight - 28;
        if (right <= left || bottom <= top)
            return;
        double X(int epoch) => first == last ? (left + right) / 2
            : left + (epoch - (double)first) / (last - (double)first) * (right - left);
        double Y(double value) => top + (high - value / scale) / (high - low) * (bottom - top);

        for (int i = 0; i <= intervals; i++)
        {
            double y = top + (bottom - top) * i / intervals;
            drawing.DrawLine(guide, new(left, y), new(right, y));
            drawing.DrawText(ticks[i], new(left - 10 - ticks[i].Width, y - ticks[i].Height / 2));
        }
        drawing.DrawLine(guide, new(left, top), new(left, bottom));
        drawing.DrawText(Label("에폭"), new(0, bottom + 7));
        int steps = (int)Math.Min(last - (double)first, Math.Max(1, (right - left) / (epochWidth + 52)));
        for (int i = 0; i <= steps; i++)
        {
            int epoch = first == last ? first : (int)Math.Round(first + (last - (double)first) * i / steps);
            var tick = Label(epoch.ToString());
            drawing.DrawText(tick, new(X(epoch) - tick.Width / 2, bottom + 7));
        }

        if (state.BestEpoch is int best && best >= first && best <= last)
        {
            var caption = Label($"Best {best}", accent);
            double x = X(best);
            drawing.DrawText(caption, new(Math.Clamp(x - caption.Width / 2, 0, Math.Max(0, ActualWidth - caption.Width)), 0));
            drawing.DrawLine(new Pen(accent, 1) { DashStyle = DashStyles.Dot }, new(x, top), new(x, bottom));
        }

        // A smaller validation marker leaves the training ring visible for equal readings.
        DrawSeries(row => row.TrainLoss, new Pen(accent, 2.25), 4.5);
        DrawSeries(row => row.ValLoss, new Pen((Brush)FindResource("ValidationLine"), 2.25) { DashStyle = DashStyles.Dash }, 3);

        void DrawSeries(Func<TrainingEpoch, double?> getLoss, Pen pen, double radius)
        {
            var line = new StreamGeometry();
            var markers = new List<Point>();
            using (var path = line.Open())
            {
                for (int i = rows.Count - 1; i >= 0; --i)
                {
                    var row = rows[i];
                    if (getLoss(row) is not double value)
                        continue;
                    var point = new Point(X(row.Epoch), Y(value));
                    bool joinsPrevious = i + 1 < rows.Count && rows[i + 1].Epoch == row.Epoch - 1
                        && getLoss(rows[i + 1]).HasValue;
                    if (joinsPrevious)
                        path.LineTo(point, true, true);
                    else
                        path.BeginFigure(point, false, false);
                    if (rows.Count <= 20 || !joinsPrevious || i == 0
                        || rows[i - 1].Epoch != row.Epoch + 1 || !getLoss(rows[i - 1]).HasValue)
                        markers.Add(point);
                }
            }
            line.Freeze();
            drawing.DrawGeometry(null, pen, line);
            var ring = new Pen(Brushes.White, 1);
            foreach (var point in markers)
                drawing.DrawEllipse(pen.Brush, ring, point, radius, radius);
        }
    }
}
