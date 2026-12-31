using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ModelAnalysisPage
{
    private async void InspectLayers(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || comparison is null || selected.Count == 0 || experimentBusy) return;
        if (!int.TryParse(TileNumber.Text, out var index) || index < 1)
        {
            ExperimentStatus.Text = "패치 번호는 1부터 시작합니다.";
            return;
        }
        var picker = new OpenFileDialog { Title = "기준 Best에서 분석할 원본 이미지", Filter = "이미지|*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.webp" };
        if (picker.ShowDialog(Window.GetWindow(this)) != true) return;
        try
        {
            var owner = workspace.ProjectPath;
            var reference = selected[Baseline];
            experimentBusy = true;
            UpdateAvailability();
            ExperimentStatus.Text = "선택한 원본으로 레이어별 특징을 계산합니다.";
            var result = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "layer_view", project_path = owner, project_digest = workspace.DatasetDigest,
                source = Identifier(reference.Key), image = picker.FileName, tile = index - 1, threads = 1
            }, "레이어 분석");
            if (workspace.ProjectPath != owner) return;
            ExperimentStatus.Text = Text(result.Output, "location");
            ShowLayers(result.Output, reference.Model + " · " + Path.GetFileName(picker.FileName));
        }
        catch (OperationCanceledException) { ExperimentStatus.Text = "레이어 분석을 취소했습니다."; }
        catch (Exception ex) { ExperimentStatus.Text = ex.Message; }
        finally { experimentBusy = false; UpdateAvailability(); }
    }

    private void ShowLayers(JsonElement output, string title)
    {
        var grid = new WrapPanel();
        var panel = new StackPanel { Margin = new Thickness(16) };
        var window = new Window
        {
            Title = "레이어별 반응 · " + title, Owner = Window.GetWindow(this),
            WindowStartupLocation = WindowStartupLocation.CenterOwner,
            Width = Math.Min(1100, SystemParameters.WorkArea.Width * .94),
            Height = Math.Min(850, SystemParameters.WorkArea.Height * .9),
            Content = new ScrollViewer { Content = panel, VerticalScrollBarVisibility = ScrollBarVisibility.Auto }
        };
        static TextBlock Caption(string label) => new()
        {
            Text = label, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(4, 3, 4, 6)
        };
        panel.Children.Add(Caption(Text(output, "location") + "  " + Text(output, "diagnostic")));
        panel.Children.Add(Caption("각 층의 채널별 절댓값을 평균하고 층마다 따로 색을 맞췄습니다. 밝을수록 그 층에서 반응이 큽니다. " +
            "색으로 층간 세기나 결함 확률을 비교할 수 없습니다. 패딩을 뺀 위치는 근사값입니다."));
        foreach (var entry in output.GetProperty("previews").EnumerateArray())
        {
            var bitmap = new BitmapImage();
            bitmap.BeginInit();
            bitmap.CacheOption = BitmapCacheOption.OnLoad;
            bitmap.UriSource = new Uri(Text(entry, "path"), UriKind.Absolute);
            bitmap.EndInit();
            bitmap.Freeze();
            var card = new StackPanel { Width = 312, Margin = new Thickness(6, 8, 6, 10) };
            card.Children.Add(Caption(Text(entry, "title")));
            card.Children.Add(new Image { Source = bitmap, Height = 238 });
            card.Children.Add(Caption(Text(entry, "note")));
            grid.Children.Add(card);
        }
        panel.Children.Add(grid);
        window.ShowDialog();
    }
}
