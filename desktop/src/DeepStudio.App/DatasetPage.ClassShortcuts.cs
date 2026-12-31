using System.Windows;
using System.Windows.Input;

namespace DeepStudio.App;

public partial class DatasetPage
{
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
