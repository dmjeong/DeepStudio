using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Media.Imaging;

namespace DeepStudio.App;

public partial class ExperimentResultWindow : Window
{
    private readonly JsonElement report;
    private readonly string directory;
    private sealed record Row(int Index, string Image, string Truth, string Before, string After, string Change);

    private static string Text(JsonElement value, string name) =>
        value.TryGetProperty(name, out var field) ? field.ToString() : "";
    private static string Number(JsonElement value, string name) =>
        value.TryGetProperty(name, out var field) && field.ValueKind == JsonValueKind.Number
            ? field.GetDouble().ToString("0.###") : "—";

    internal ExperimentResultWindow(string path)
    {
        InitializeComponent();
        directory = Path.GetDirectoryName(path)!;
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        report = document.RootElement.Clone();
        var rows = report.GetProperty("rows");
        var models = report.GetProperty("models").EnumerateArray().Select((m, i) => new
        {
            Model = $"{i + 1} · {Text(m, "label")}",
            Evaluated = $"{Text(m, "evaluated")}/{rows.GetArrayLength()}",
            Missed = $"{Text(m, "fn")}/{Text(m, "support")}",
            False = Text(report, "task") == "classify" ? "—" : Text(m, "fp"),
            Rate = Number(m, "false_per_normal"),
            Time = $"{Number(m, "p50_ms")} / {Number(m, "p95_ms")}",
            Quality = m.TryGetProperty("segmentation", out var seg)
                ? string.Join("\n", seg.GetProperty("per_class").EnumerateArray().Select(c =>
                    $"{Text(c, "name")}  {Number(c, "iou")} / {Number(c, "pixel_recall")}")) : "—"
        }).ToArray();
        if (models.Length < 1 || rows.GetArrayLength() < 1) throw new InvalidDataException("평가 데이터가 없습니다.");
        foreach (var entry in rows.EnumerateArray())
        {
            var points = entry.GetProperty("models");
            var changes = entry.GetProperty("changes");
            if (changes.GetArrayLength() != models.Length ||
                changes.EnumerateArray().Any(delta => delta.GetArrayLength() != models.Length))
                throw new InvalidDataException("모델별 오답 비교 결과가 부족합니다.");
            if (points.GetArrayLength() != models.Length) throw new InvalidDataException("모델별 결과가 부족합니다.");
            foreach (var point in points.EnumerateArray())
                if (!point.TryGetProperty("reason", out _))
                {
                    _ = point.GetProperty("fp").GetInt32();
                    _ = point.GetProperty("missing").GetArrayLength();
                }
        }
        Policy.Text = Text(report, "policy");
        Summary.Text = $"{Text(report, "id")} · {Text(report, "threads")} 스레드   {Text(report, "paired_summary")}";
        Measures.ItemsSource = models;
        Base.ItemsSource = Candidate.ItemsSource = models.Select(m => m.Model).ToArray();
        Base.SelectedIndex = 0;
        Candidate.SelectedIndex = models.Length > 1 ? 1 : 0;
    }

    private static string Describe(JsonElement row)
    {
        if (row.TryGetProperty("reason", out var reason)) return reason.ToString();
        var missed = string.Join(", ", row.GetProperty("missing").EnumerateArray().Select(v => v.ToString()));
        string falseCount = Text(row, "fp");
        return (missed.Length > 0 ? $"누락 {missed}" : Text(row, "prediction")) +
               (falseCount == "0" ? "" : $" · 과검 {falseCount}");
    }

    private void Changed(object sender, RoutedEventArgs e)
    {
        if (Base.SelectedIndex < 0 || Candidate.SelectedIndex < 0) return;
        var data = new List<Row>();
        int index = 0;
        foreach (var row in report.GetProperty("rows").EnumerateArray())
        {
            var values = row.GetProperty("models");
            var left = values[Base.SelectedIndex];
            var right = values[Candidate.SelectedIndex];
            string delta = row.GetProperty("changes")[Base.SelectedIndex][Candidate.SelectedIndex].ToString();
            if (Errors.IsChecked != true || delta is not ("모두 정답" or "정답 없음"))
                data.Add(new(index, Text(row, "image"), Text(left, "truth"), Describe(left), Describe(right), delta));
            ++index;
        }
        Images.ItemsSource = data;
        Images.SelectedIndex = data.Count > 0 ? 0 : -1;
    }

    private void ShowImage(object sender, RoutedEventArgs e)
    {
        BitmapImage? Load(string key)
        {
            if (Images.SelectedItem is not Row row) return null;
            string path = Path.Combine(directory, row.Index.ToString(), key + ".png");
            if (!File.Exists(path)) return null;
            try
            {
                using var stream = File.OpenRead(path);
                var image = new BitmapImage();
                image.BeginInit();
                image.CacheOption = BitmapCacheOption.OnLoad;
                image.DecodePixelWidth = 400;
                image.StreamSource = stream;
                image.EndInit();
                image.Freeze();
                return image;
            }
            catch (Exception) { return null; }
        }
        OriginalImage.Source = Load("source");
        TargetImage.Source = Load("target");
        BaseImage.Source = Load(Base.SelectedIndex.ToString());
        CandidateImage.Source = Load(Candidate.SelectedIndex.ToString());
    }
}
