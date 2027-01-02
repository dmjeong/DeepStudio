using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class AlignmentPage
{
    private void PretrainedChanged(object sender, RoutedEventArgs args)
    {
        Freeze.IsEnabled = WeightPanel.IsEnabled = Pretrained.IsChecked == true;
        if (!Freeze.IsEnabled) Freeze.IsChecked = false;
    }

    private void Browse(object sender, RoutedEventArgs args)
    {
        var (target, filter) = (((Button)sender).Tag as string) switch
        {
            "model" => (Model, "정렬 모델|*.pt;*.json;*.dvsenc"),
            "weights" => (Weights, "RF-DETR 공식 가중치|*.pth"),
            _ => (KeyPath, "DeepStudio 키|*.key")
        };
        var dialog = new OpenFileDialog { Filter = filter };
        if (dialog.ShowDialog(Window.GetWindow(this)) == true) target.Text = dialog.FileName;
    }

    private static double Number(TextBox input, string name)
    {
        if (!double.TryParse(input.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) || !double.IsFinite(value))
            throw new InvalidDataException($"{name} 값을 확인하세요.");
        return value;
    }

    private static int Integer(TextBox input, string name)
    {
        if (!int.TryParse(input.Text, out int value) || value < 1)
            throw new InvalidDataException($"{name} 값을 양의 정수로 입력하세요.");
        return value;
    }

    private async void Run(object sender, RoutedEventArgs args)
    {
        try
        {
            if (!workspace.CanEdit) return;
            string action = (string)((Button)sender).Tag;
            bool training = action == "train";
            bool single = action is "infer" or "rectify";
            if (single && (Current == null || frame == null || Files.SelectedItems.Count != 1))
                throw new InvalidDataException("검사할 영상 한 장을 선택하세요.");
            if (!training && !File.Exists(Model.Text.Trim()))
                throw new InvalidDataException("정렬 학습 결과 또는 배포 모델을 선택하세요.");
            if (action == "export" && !Model.Text.Trim().EndsWith(".pt", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("ONNX 내보내기는 정렬 학습에서 만든 best.pt를 선택하세요.");
            Save();
            var request = new
            {
                kind = "alignment_job", action, manifest = Manifest, threads = 4,
                model = Model.Text.Trim(), key = KeyPath.Text.Trim(), weights = Weights.Text.Trim(),
                device = Device.SelectedIndex switch { 1 => "cuda", 2 => "cpu", _ => "auto" },
                score = Number(Score, "최소 점수"), tolerance = Number(Tolerance, "허용 잔차"),
                size = training ? Integer(Side, "입력 크기") : 0, batch = training ? Integer(Batch, "배치") : 0,
                lr = training ? Number(Rate, "학습률") : 0, epochs = training ? Integer(Epochs, "에폭") : 0,
                pretrained = Pretrained.IsChecked == true, freeze = Freeze.IsChecked == true,
                image = single ? SourceFile(Current!) : "", int8 = Int8.IsChecked == true
            };
            ClearInference();
            Log.Clear();
            Stop.IsEnabled = true;
            string activity = $"{((Button)sender).Content} 진행 중";
            Status.Text = activity;
            var job = await workspace.RunWorkspaceJobAsync(request, activity, item =>
            {
                if (item.GetProperty("event").GetString() != "log_message") return;
                string line = item.GetProperty("args")[0].GetString() ?? "";
                Status.Text = line;
                Log.AppendText(line + Environment.NewLine);
                Log.ScrollToEnd();
            });
            var result = job.Output;
            if (result.TryGetProperty("folder", out var path))
            {
                output = path.GetString()!;
                Log.AppendText(output + Environment.NewLine);
            }
            if (training)
            {
                Model.Text = result.GetProperty("model").GetString()!;
                Save();
            }
            if (single) ShowResult(result);
            if (action == "export") Details.IsExpanded = true;
            Status.Text = result.TryGetProperty("message", out var text) ? text.GetString() : "선택 영상 검사 완료";
        }
        catch (Exception ex) { Error(ex); }
        finally { Stop.IsEnabled = false; }
    }

    private async void Cancel(object sender, RoutedEventArgs args) => await workspace.CancelAsync();

    internal void Verify(string path)
    {
        Directory.CreateDirectory(path);
        LoadFolder(path);
        var pixels = new byte[512 * 384];
        for (int y = 0; y < 384; y++)
        for (int x = 0; x < 512; x++)
        {
            bool chip = x >= 100 && x < 412 && y >= 66 && y < 318;
            bool pad = y >= 121 && y < 263 && (x - 124) % 46 is >= 0 and < 34 && (y - 121) % 39 < 28;
            pixels[y * 512 + x] = (byte)(chip ? (pad ? 134 : 181) : 57);
        }
        double[][] marks = [[110,76], [402,76], [402,308], [110,308], [154,96]];
        foreach (var p in marks)
        for (int dy = -5; dy <= 5; dy++)
        for (int dx = -5; dx <= 5; dx++)
            if (dx * dx + dy * dy <= 25) pixels[((int)p[1]+dy)*512+(int)p[0]+dx] = 231;
        string name = Path.Combine(path, "reference.png");
        var encoder = new System.Windows.Media.Imaging.PngBitmapEncoder();
        encoder.Frames.Add(System.Windows.Media.Imaging.BitmapFrame.Create(
            System.Windows.Media.Imaging.BitmapSource.Create(512, 384, 96, 96,
                System.Windows.Media.PixelFormats.Gray8, null, pixels, 512)));
        using (var stream = File.Create(name)) encoder.Save(stream);
        AddFiles([name]);
        foreach (var p in marks) Place(p);
        Undo(this, new RoutedEventArgs());
        Place(marks[4]);
        UseReference(this, new RoutedEventArgs());
        LoadFolder(path);
        if (Current?.Reference != true || Current.Points.Count != 5 || Current.Points[4][0] != 154 || frame == null)
            throw new InvalidDataException("위치 정렬 기준점 편집과 다시 열기 검증 실패");
    }
}
