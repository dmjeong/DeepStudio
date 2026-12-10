using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class MainWindow : Window
{
    private readonly Workspace workspace;

    internal MainWindow(Workspace workspace)
    {
        this.workspace = workspace;
        InitializeComponent();
        DataContext = workspace;
    }

    private void Navigate(object sender, SelectionChangedEventArgs e)
    {
        if (ProjectPage is null || ModelsPage is null)
            return;
        ProjectPage.Visibility = Navigation.SelectedIndex == 0 ? Visibility.Visible : Visibility.Collapsed;
        ModelsPage.Visibility = Navigation.SelectedIndex == 1 ? Visibility.Visible : Visibility.Collapsed;
    }

    private async void OpenProject(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog { Filter = "DeepStudio 프로젝트 (*.dvproj)|*.dvproj" };
        if (dialog.ShowDialog(this) == true)
            await workspace.OpenProjectAsync(dialog.FileName);
    }
}
