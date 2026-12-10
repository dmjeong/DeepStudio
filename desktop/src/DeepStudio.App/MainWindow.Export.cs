using System.IO;
using System.Windows;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class MainWindow
{
    private void PickExportCheckpoint(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog
        {
            Title = "내보낼 체크포인트 선택",
            Filter = "PyTorch 체크포인트 (*.pt;*.pth)|*.pt;*.pth",
            InitialDirectory = Path.GetDirectoryName(workspace.ExportCheckpointPath) ?? workspace.ProjectDirectory,
        };
        if (picker.ShowDialog(this) != true)
            return;
        try { workspace.SetExportCheckpoint(picker.FileName); }
        catch (FileNotFoundException error)
        {
            MessageBox.Show(this, error.Message, "체크포인트", MessageBoxButton.OK, MessageBoxImage.Information);
        }
    }

    private void UseLatestExportCheckpoint(object sender, RoutedEventArgs e) => workspace.SetExportCheckpoint(null);
}
