using System.Windows;
using System.Windows.Input;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private MaskPoint MaskPolygonPoint(Point point)
    {
        var source = new MaskPoint(Math.Clamp(point.X, 0, imageWidth), Math.Clamp(point.Y, 0, imageHeight));
        return SnapGuides.IsChecked == true && mask is { } editor
            ? editor.SnapToBoundary(source, 6 / Scale.ScaleX)
            : source;
    }

    private BoxPoint SnapBoxPoint(BoxPoint point, int excludedIndex)
    {
        if (SnapGuides.IsChecked != true || boxEditing is not { } editor)
            return point;
        double best = Math.Pow(8 / Scale.ScaleX, 2);
        var nearest = point;
        for (int i = 0; i < editor.Rows.Length; i++)
        {
            if (i == excludedIndex)
                continue;
            var corners = editor.Rows[i].Corners;
            for (int j = 0; j < corners.Length; j++)
            {
                var a = corners[j];
                var b = corners[(j + 1) % corners.Length];
                Consider(a);
                Consider(new((a.X + b.X) / 2, (a.Y + b.Y) / 2));
            }
        }
        return nearest;

        void Consider(BoxPoint target)
        {
            double dx = (target.X - point.X) * imageWidth;
            double dy = (target.Y - point.Y) * imageHeight;
            double distance = dx * dx + dy * dy;
            if (distance < best)
            {
                best = distance;
                nearest = target;
            }
        }
    }

    private bool TryClassShortcut(Key key)
    {
        if (!Classes.IsEnabled || !(datasetTask == "segment" || IsBoxTask))
            return false;
        int? offset = key switch
        {
            >= Key.F1 and <= Key.F12 => key - Key.F1,
            >= Key.D1 and <= Key.D9 => key - Key.D1,
            >= Key.NumPad1 and <= Key.NumPad9 => key - Key.NumPad1,
            _ => null,
        };
        if (offset is not int index || Classes.Items.OfType<Label>().ElementAtOrDefault(index) is not Label label)
            return false;
        Classes.SelectedItem = label;
        if (ChangeBoxClassButton.IsEnabled && SelectBoxTool.IsChecked == true)
            ChangeBoxClass(this, new RoutedEventArgs());
        else if (ReclassifyMaskButton.IsEnabled && SelectMaskTool.IsChecked == true)
            ApplyMaskComponentClass(checked((byte)label.Id));
        return true;
    }
}
