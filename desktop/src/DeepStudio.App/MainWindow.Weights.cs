using System.IO;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class MainWindow
{
    private async Task<bool> EnsureTrainingWeightsAsync(ModeOption mode)
    {
        if (mode.Asset.ValueKind != System.Text.Json.JsonValueKind.Object ||
            (Enabled(mode.Capabilities, "patchcore") &&
             recipeOverrides.TryGetValue("patchcore_weight_source", out var source) && source is "backbone" or "patchcore"))
            return true;
        string name = Get(mode.Asset, "file"), id = Get(mode.Asset, "id");
        if (File.Exists(mode.PreparedPath)) return true;

        bool offline = Enabled(mode.Asset, "offline");
        string? failure = null;
        var path = workspace.ProjectPath;
        while (workspace.CanEdit && path == workspace.ProjectPath && ReferenceEquals(mode, TrainingMode.SelectedItem))
        {
            var prompt = new Window
            {
                Title = "사전학습 가중치 준비", Width = 492, SizeToContent = SizeToContent.Height, Owner = this,
                ResizeMode = ResizeMode.NoResize, WindowStartupLocation = WindowStartupLocation.CenterOwner
            };
            var body = new StackPanel { Margin = new Thickness(22) };
            body.Children.Add(new TextBlock { Text = name, FontWeight = FontWeights.SemiBold, FontSize = 16 });
            body.Children.Add(new TextBlock { Margin = new Thickness(0,10,0,16), Text = offline
                ? "설치 파일 옆 DeepStudio-Weights 폴더 또는 사내 가중치 폴더에서 찾습니다. 파일을 직접 선택할 수도 있습니다."
                : "이 가중치를 준비한 뒤 현재 설정으로 계속합니다. 직접 받은 파일을 선택할 수도 있습니다." });
            if (failure is not null) body.Children.Add(new TextBox { Text = failure, IsReadOnly = true, MaxHeight = 136,
                TextWrapping = TextWrapping.Wrap, VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Margin = new Thickness(0,0,0,14) });
            var row = new WrapPanel { HorizontalAlignment = HorizontalAlignment.Right };
            var auto = new Button { Content = offline ? "사내 폴더에서 준비" : "자동으로 받기", Style = (Style)FindResource("PrimaryButton") };
            var manual = new Button { Content = "파일 선택", Margin = new Thickness(8,0,8,0) };
            var cancel = new Button { Content = "취소", IsCancel = true };
            row.Children.Add(auto);
            row.Children.Add(manual);
            row.Children.Add(cancel);
            body.Children.Add(row);
            prompt.Content = body;
            string? local = null;
            auto.Click += (_, _) => prompt.DialogResult = true;
            manual.Click += (_, _) =>
            {
                var picker = new OpenFileDialog { Title = name, Filter = "가중치|*.pth;*.pt;*.safetensors;*.tar|모든 파일|*.*" };
                if (picker.ShowDialog(prompt) != true) return;
                local = picker.FileName;
                prompt.DialogResult = true;
            };
            if (prompt.ShowDialog() != true) return false;
            try
            {
                var job = await workspace.RunWorkspaceJobAsync(new { kind = "model_settings_job",
                    action = local is null ? "weights_prepare" : "weights_import", path = local, asset_id = id }, $"가중치 확인 중 · {name}");
                var asset = job.Output.GetProperty("assets")[0];
                if (Get(asset, "status") != "ready") throw new InvalidDataException(Get(asset, "detail"));
                if (workspace.ProjectPath != path || !ReferenceEquals(mode, TrainingMode.SelectedItem)) return false;
                ProbeStatus.Text = $"가중치 확인 완료 · {name}";
                mode.PreparedPath = Get(asset, "path");
                ApplyMode();
                return true;
            }
            catch (OperationCanceledException) { return false; }
            catch (Exception ex) { failure = ex.Message; }
        }
        return false;
    }
}
