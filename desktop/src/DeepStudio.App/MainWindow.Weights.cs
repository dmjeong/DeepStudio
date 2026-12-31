using System.IO;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class MainWindow
{
    private async void ChooseTransferFolder(object sender, RoutedEventArgs e)
    {
        var mode = TrainingMode.SelectedItem;
        var path = workspace.ProjectPath;
        if (await ModelSettings.SetFolderAsync(this) && workspace.ProjectPath == path && ReferenceEquals(mode, TrainingMode.SelectedItem))
            ChooseWeight(CheckpointInput);
    }

    private async Task<bool> EnsureTrainingWeightsAsync(ModeOption mode)
    {
        if (mode.Asset.ValueKind != System.Text.Json.JsonValueKind.Object ||
            (Enabled(mode.Capabilities, "patchcore") &&
             recipeOverrides.TryGetValue("patchcore_weight_source", out var source) && source is "backbone" or "patchcore"))
            return true;
        string name = Get(mode.Asset, "file"), id = Get(mode.Asset, "id");
        bool offline = Enabled(mode.Asset, "offline");
        string? failure = null;
        var path = workspace.ProjectPath;
        bool Current() => workspace.ProjectPath == path && ReferenceEquals(mode, TrainingMode.SelectedItem);
        // Only explicit download/setup requests may fall through to the normal provider.
        string action = ModelSettings.WeightFolder.Length > 0 ? "weights_folder_import"
            : File.Exists(mode.PreparedPath) ? "verify" : "";
        while (workspace.CanEdit && Current())
        {
            string? local = null;
            if (action.Length == 0)
            {
                action = PromptWeight(name, offline, failure, out local);
                if (action.Length == 0) return false;
                if (action == "weights_folder_import" && !await ModelSettings.SetFolderAsync(this))
                {
                    action = "";
                    continue;
                }
                if (!Current()) return false;
            }
            try
            {
                var job = await workspace.RunWorkspaceJobAsync(new { kind = "model_settings_job",
                    action, path = local, asset_id = id, skip_folder = action == "weights_prepare" }, $"가중치 확인 중 · {name}");
                var asset = job.Output.GetProperty("assets")[0];
                if (Get(asset, "status") != "ready")
                    throw new InvalidDataException(Get(asset, "folder_detail") is { Length: > 0 } issue ? issue : Get(asset, "detail"));
                if (!Current()) return false;
                ProbeStatus.Text = $"가중치 확인 완료 · {name}";
                mode.PreparedPath = Get(asset, "path");
                ApplyMode();
                return true;
            }
            catch (OperationCanceledException) { return false; }
            catch (Exception ex) { failure = ex.Message; action = ""; }
        }
        return false;
    }

    private string PromptWeight(string name, bool offline, string? failure, out string? file)
    {
        var prompt = new Window
        {
            Title = "사전학습 가중치 준비", Width = 550, SizeToContent = SizeToContent.Height, Owner = this,
            ResizeMode = ResizeMode.NoResize, WindowStartupLocation = WindowStartupLocation.CenterOwner
        };
        var body = new StackPanel { Margin = new Thickness(20) };
        body.Children.Add(new TextBlock { Text = name, FontWeight = FontWeights.SemiBold, FontSize = 16, TextWrapping = TextWrapping.Wrap });
        body.Children.Add(new TextBlock { Margin = new Thickness(0,10,0,12), TextWrapping = TextWrapping.Wrap,
            Text = ModelSettings.WeightFolder.Length > 0 ? $"지정 폴더 · {ModelSettings.WeightFolder}"
            : "이미 받은 가중치가 있다면 폴더를 지정하세요. 다음 학습에서도 같은 폴더를 먼저 찾습니다." });
        if (failure is not null) body.Children.Add(new TextBox { Text = failure, IsReadOnly = true, MaxHeight = 136,
            TextWrapping = TextWrapping.Wrap, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Margin = new Thickness(0,0,0,14) });
        var row = new WrapPanel { HorizontalAlignment = HorizontalAlignment.Right };
        var folder = new Button { Content = "폴더 지정", Style = (Style)FindResource("PrimaryButton") };
        var manual = new Button { Content = "파일 선택", Margin = new Thickness(8,0,8,0) };
        var auto = new Button { Content = offline ? "사내 경로 확인" : "자동으로 받기", Margin = new Thickness(0,0,8,0) };
        row.Children.Add(folder);
        row.Children.Add(manual);
        row.Children.Add(auto);
        row.Children.Add(new Button { Content = "취소", IsCancel = true });
        body.Children.Add(row);
        prompt.Content = body;
        string? local = null;
        string action = "";
        folder.Click += (_, _) => { action = "weights_folder_import"; prompt.DialogResult = true; };
        auto.Click += (_, _) => { action = "weights_prepare"; prompt.DialogResult = true; };
        manual.Click += (_, _) =>
        {
            var picker = new OpenFileDialog { Title = name, Filter = "가중치|*.pth;*.pt;*.safetensors;*.tar|모든 파일|*.*" };
            if (picker.ShowDialog(prompt) != true) return;
            local = picker.FileName;
            action = "weights_import";
            prompt.DialogResult = true;
        };
        prompt.ShowDialog();
        file = local;
        return action;
    }
}
