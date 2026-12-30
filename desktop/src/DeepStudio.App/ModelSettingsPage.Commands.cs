using System.Windows;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ModelSettingsPage
{
    internal int CatalogCount => ModelRows.Items.Count;
    private string? trustStore;

    private void ChooseTrustStore(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Filter = "서명 공개 키 목록 (*.json)|*.json" };
        if (picker.ShowDialog(Window.GetWindow(this)) == true)
        {
            trustStore = picker.FileName;
            Message.Text = $"현재 창에서 사용할 Docker 팩 공개 키 목록 · {trustStore}";
        }
    }

    private async void RestorePack(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || loading)
            return;
        var picker = new OpenFolderDialog { Title = "모델 보관 폴더에서 복원할 팩 선택" };
        if (picker.ShowDialog(Window.GetWindow(this)) != true)
            return;
        try
        {
            await workspace.RunWorkspaceJobAsync(
                new { kind = "model_settings_job", action = "pack_restore", path = picker.FolderName },
                "보관된 모델 팩 복원 중");
            CatalogChanged?.Invoke(this, EventArgs.Empty);
            await ActivateAsync();
        }
        catch (Exception error)
        {
            Message.Text = error.Message;
        }
    }

    private async void ShowPackActions(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || loading)
            return;
        if (ModelRows.SelectedItem is not ModelRow { Version.Length: > 0 } pack)
        {
            Message.Text = "설치된 추가 모델 팩을 선택하세요.";
            return;
        }
        var window = new PackActionsWindow(workspace, pack.Id, pack.Name, pack.Version, pack.Versions, pack.Capabilities, pack.Options)
        {
            Owner = Window.GetWindow(this)
        };
        window.ShowDialog();
        if (window.Changed)
        {
            CatalogChanged?.Invoke(this, EventArgs.Empty);
            await ActivateAsync();
        }
    }
}
