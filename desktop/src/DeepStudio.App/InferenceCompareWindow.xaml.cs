using System.Globalization;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;

namespace DeepStudio.App;

internal sealed record SavedInferenceRun(string Id, string Label)
{
    internal static SavedInferenceRun[] Read(JsonElement response) =>
        response.GetProperty("runs").EnumerateArray().Select(row =>
        {
            string id = row.GetProperty("id").GetString()!;
            var date = row.GetProperty("finished_at").GetString();
            if (DateTimeOffset.TryParse(date, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var timestamp))
                date = timestamp.ToLocalTime().ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.CurrentCulture);
            var total = row.GetProperty("output").GetProperty("completed").GetInt32();
            return new SavedInferenceRun(id, $"{date} · {total:N0}장 · {id[..Math.Min(8, id.Length)]}");
        }).ToArray();
}

public partial class InferenceCompareWindow : Window
{
    private sealed record ModelRow(string Model, int Successful, string Measures, string ModelMs, string TotalMs, string Status);
    private sealed record ClassRow(string Model, string Name, string Measures, string Support);
    private readonly Workspace workspace;
    private readonly string projectPath;
    private bool comparing;

    internal InferenceCompareWindow(Workspace workspace, string projectPath)
    {
        this.workspace = workspace;
        this.projectPath = projectPath;
        InitializeComponent();
        Loaded += Open;
    }

    private async void Open(object sender, RoutedEventArgs e)
    {
        Loaded -= Open;
        try
        {
            var response = await workspace.RequestAsync("inference_runs", new { project_path = projectPath });
            var runs = SavedInferenceRun.Read(response);
            SavedRuns.ItemsSource = runs;
            if (runs.Length < 2)
                Status.Text = "프로젝트에 같은 시험셋으로 추론한 기록을 두 개 이상 보관하세요.";
        }
        catch (Exception error) { Status.Text = error.Message; }
    }

    private void SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (CompareButton is null || comparing)
            return;
        int count = SavedRuns.SelectedItems.Count;
        CompareButton.IsEnabled = count is >= 2 and <= 8;
        Models.ItemsSource = PerClass.ItemsSource = null;
        Summary.Text = Policy.Text = "";
        Status.Text = count > 8 ? "최대 8개 기록까지 비교할 수 있습니다." : "";
    }

    private async void Compare(object sender, RoutedEventArgs e)
    {
        var ids = SavedRuns.SelectedItems.Cast<SavedInferenceRun>().Select(run => run.Id).ToArray();
        if (comparing || ids.Length is < 2 or > 8)
            return;
        comparing = true;
        SavedRuns.IsEnabled = CompareButton.IsEnabled = false;
        Models.ItemsSource = PerClass.ItemsSource = null;
        Summary.Text = Policy.Text = "";
        Status.Text = "보관 결과와 공통 정답을 비교 중입니다.";
        try
        {
            var result = await workspace.RequestAsync("inference_compare", new { project_path = projectPath, run_ids = ids });
            var roi = result.GetProperty("roi");
            string region = roi.ValueKind == JsonValueKind.Object
                ? $"중앙 {roi.GetProperty("width").GetInt32()}×{roi.GetProperty("height").GetInt32()} px" : "원본 전체";
            Summary.Text = $"입력 {result.GetProperty("total").GetInt32():N0}장 · 공통 성공 {result.GetProperty("paired").GetInt32():N0}장 · " +
                $"공통 평가 {result.GetProperty("ground_truth_count").GetInt32():N0}장 · {region}";
            Policy.Text = Text(result, "policy");
            Render(result);
            Status.Text = "평가하지 못한 값은 —로 표시합니다. 시간 중앙값은 값이 있는 공통 성공 영상 기준입니다.";
        }
        catch (Exception error) { Status.Text = error.Message; }
        finally
        {
            comparing = false;
            SavedRuns.IsEnabled = true;
            CompareButton.IsEnabled = SavedRuns.SelectedItems.Count is >= 2 and <= 8;
        }
    }

    private void Render(JsonElement result)
    {
        string task = Text(result, "task");
        var summaries = new List<ModelRow>();
        var classes = new List<ClassRow>();
        foreach (var row in result.GetProperty("rows").EnumerateArray())
        {
            var model = Text(row, "model");
            string hash = Text(row, "model_sha256");
            if (hash.Length >= 8)
                model += $" · {hash[..8]}";
            var metrics = row.GetProperty("metrics");
            string quality = task switch
            {
                "classify" => Measures(metrics, ("accuracy", "정확도"), ("precision_macro", "정밀도"), ("recall_macro", "재현율")),
                "detect" => Measures(metrics, ("mAP_50", "mAP50"), ("mAP_50_95", "mAP50–95"), ("recall", "재현율")),
                "segment" => Measures(metrics, ("foreground_miou", "전경 mIoU"), ("mIoU", "전체 mIoU"), ("dice_score", "Dice")),
                "anomaly" => Measures(metrics, ("auroc", "AUROC"), ("recall", "불량 재현율")),
                _ => "—",
            };
            if (metrics.TryGetProperty("false_alarms", out var alarms) && alarms.ValueKind == JsonValueKind.Number)
                quality += $" · 과검 {alarms.GetInt32():N0}";
            var reason = Text(row, "reason");
            summaries.Add(new(model, row.GetProperty("successful").GetInt32(), quality,
                TimeCell(row, "inference_p50_ms", "timed"), TimeCell(row, "elapsed_p50_ms", "elapsed_timed"),
                reason.Length == 0 ? "평가 완료" : reason));

            foreach (var entry in row.GetProperty("per_class").EnumerateArray())
            {
                string values = task switch
                {
                    "classify" => Measures(entry, ("precision", "정밀도"), ("recall", "재현율"), ("f1", "F1")),
                    "detect" => Measures(entry, ("ap_50", "AP50"), ("ap_50_95", "AP50–95")),
                    "segment" => Measures(entry, ("iou", "IoU"), ("dice", "Dice")),
                    _ => "—",
                };
                string support = entry.TryGetProperty("support", out var count) && count.ValueKind == JsonValueKind.Number
                    ? $"{count.GetInt64():N0}" : entry.TryGetProperty("gt_pixels", out var pixels) && pixels.ValueKind == JsonValueKind.Number
                    ? $"{pixels.GetInt64():N0} px" : "—";
                classes.Add(new(model, Text(entry, "name"), values, support));
            }
        }
        Models.ItemsSource = summaries;
        PerClass.ItemsSource = classes;
    }

    private static string Measures(JsonElement row, params (string Key, string Label)[] metrics) =>
        string.Join(" · ", metrics.Select(metric => row.TryGetProperty(metric.Key, out var value) && value.ValueKind == JsonValueKind.Number
            ? $"{metric.Label} {value.GetDouble():P1}" : $"{metric.Label} —"));

    private static string TimeCell(JsonElement row, string key, string count) =>
        row.GetProperty(key) is { ValueKind: JsonValueKind.Number } value
            ? $"{value.GetDouble():N2} ({row.GetProperty(count).GetInt32():N0}장)" : "—";

    private static string Text(JsonElement row, string key) =>
        row.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";
}
