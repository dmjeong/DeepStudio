using System.Windows;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ModelSettingsPage
{
    internal string WeightFolder { get; private set; } = "";

    internal void DisplayFolder(string path)
    {
        WeightFolder = path;
        SourceFolderLabel.Text = path.Length == 0 ? "지정 안 됨" : path;
        LoadFolderButton.IsEnabled = ClearFolderButton.IsEnabled = path.Length != 0;
    }

    internal async Task<bool> SetFolderAsync(Window owner, bool clear = false)
    {
        if (workspace?.CanEdit != true || loading) return false;
        string? path = null;
        if (!clear)
        {
            var picker = new OpenFolderDialog { Title = "사전학습 가중치 원본 폴더 선택" };
            if (picker.ShowDialog(owner) != true) return false;
            path = picker.FolderName;
        }

        loading = true;
        try
        {
            var job = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "model_settings_job", action = clear ? "weights_folder_clear" : "weights_folder_set", path
            }, "가중치 폴더 설정 중");
            DisplayFolder(Field(job.Output, "weights_folder"));
            Message.Text = clear ? "폴더 지정을 해제했습니다. 가져온 가중치는 유지합니다."
                : "폴더를 기억했습니다. 일괄 가져오기를 누르거나 필요한 모델을 학습할 때 가져오세요.";
            for (int i = 0; i < weights.Count; ++i)
                if (weights[i].FolderResult.Length != 0)
                    weights[i] = weights[i] with { FolderResult = "", Detail = "" };
            return true;
        }
        catch (OperationCanceledException) { return false; }
        catch (Exception error)
        {
            MessageBox.Show(owner, error.Message, "가중치 폴더", MessageBoxButton.OK, MessageBoxImage.Warning);
            return false;
        }
        finally { loading = false; }
    }

    private async void ChooseFolder(object sender, RoutedEventArgs e) => await SetFolderAsync(Window.GetWindow(this));
    private async void ClearFolder(object sender, RoutedEventArgs e) => await SetFolderAsync(Window.GetWindow(this), clear: true);

    private async void ImportFolder(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || loading || WeightFolder.Length == 0) return;
        loading = true;
        try
        {
            var job = await workspace.RunWorkspaceJobAsync(
                new { kind = "model_settings_job", action = "weights_folder_import" }, "폴더에서 가중치 검증 및 등록 중");
            var rows = job.Output.GetProperty("assets").EnumerateArray().ToArray();
            int Count(string result) => rows.Count(row => Field(row, "folder_result") == result);
            weights.Clear();
            foreach (var row in rows.OrderBy(row => Field(row, "folder_result") switch
                     { "rejected" => 0, "imported" => 1, "existing" => 2, _ => 3 }))
                weights.Add(ReadWeight(row));
            WeightRows.SelectedItem = weights.FirstOrDefault();
            if (WeightRows.SelectedItem is WeightRow selected) WeightRows.ScrollIntoView(selected);
            Message.Text = $"가져옴 {Count("imported")} · 기존 사용 {Count("existing")} · 확인 필요 {Count("rejected")} · 해당 파일 없음 {Count("missing")}"
                + (Count("rejected") > 0 ? "  |  확인이 필요한 행을 선택하면 아래에 이유가 표시됩니다." : "");
        }
        catch (OperationCanceledException)
        {
            Message.Text = "중지했습니다. 이미 가져온 가중치는 유지됩니다. 목록을 새로 고쳐 확인하세요.";
        }
        catch (Exception error) { Message.Text = error.Message; }
        finally
        {
            loading = false;
            CatalogChanged?.Invoke(this, EventArgs.Empty);
        }
    }
}
