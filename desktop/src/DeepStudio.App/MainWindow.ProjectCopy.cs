using System.IO;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class MainWindow
{
    private async void CopyProject(object sender, RoutedEventArgs e)
    {
        if (!workspace.CanCopyProject || !Dataset.CanLeaveImage())
            return;
        var parent = new OpenFolderDialog { Title = "복사본을 만들 상위 폴더 선택",
            InitialDirectory = Path.GetDirectoryName(workspace.ProjectDirectory) };
        if (parent.ShowDialog(this) != true)
            return;

        var folder = new TextBox { Text = Path.GetFileName(workspace.ProjectDirectory) + " - 복사본", Margin = new Thickness(0, 6, 0, 12) };
        var create = new Button { Content = "복사본 만들기", IsDefault = true, HorizontalAlignment = HorizontalAlignment.Right };
        var content = new StackPanel { Margin = new Thickness(16) };
        content.Children.Add(new TextBlock { Text = "새 복사본 폴더 이름" });
        content.Children.Add(folder);
        content.Children.Add(create);
        var dialog = new Window { Title = "프로젝트 복사", Owner = this, Content = content, Width = 420,
            ResizeMode = ResizeMode.NoResize, SizeToContent = SizeToContent.Height, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        dialog.Loaded += (_, _) => { folder.Focus(); folder.SelectAll(); };
        create.Click += (_, _) =>
        {
            string name = folder.Text.Trim();
            if (name.Length > 0 && name is not ("." or "..") && name.IndexOfAny(Path.GetInvalidFileNameChars()) < 0)
                dialog.DialogResult = true;
            else
                MessageBox.Show(dialog, "새 폴더의 이름을 입력하세요.", "프로젝트 복사");
        };
        if (dialog.ShowDialog() == true && await workspace.CopyProjectAsync(Path.Combine(parent.FolderName, folder.Text.Trim())))
            Dataset.ResetDocument();
    }
}
