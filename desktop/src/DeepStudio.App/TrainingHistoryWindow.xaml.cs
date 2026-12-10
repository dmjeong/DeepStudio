using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;

namespace DeepStudio.App;

public partial class TrainingHistoryWindow : Window
{
    private sealed record Run(string Model, string Date, string Status, int Best, string Metric, string CsvPath, JsonElement Data);
    private readonly Workspace workspace;
    private readonly CancellationTokenSource closed = new();
    private static readonly JsonSerializerOptions Pretty = new() { WriteIndented = true,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    internal TrainingHistoryWindow(Workspace workspace)
    {
        this.workspace = workspace;
        InitializeComponent();
        Loaded += Load;
        Closed += (_, _) => closed.Cancel();
    }

    private async void Load(object sender, RoutedEventArgs e)
    {
        try
        {
            var history = await workspace.RequestAsync("training_history", new { project_path = workspace.ProjectPath });
            Runs.ItemsSource = history.GetProperty("runs").EnumerateArray().Select(row =>
            {
                var config = row.GetProperty("config_snapshot");
                string model = Text(config, "model_id");
                if (model.Length == 0 && config.TryGetProperty("model", out var original) && original.ValueKind == JsonValueKind.Object)
                    model = Text(original, "model_id");
                var metric = row.GetProperty("best_metric");
                return new Run(model, Text(row, "started_at"), Text(row, "status"), row.GetProperty("best_epoch").GetInt32(),
                    $"{Text(row, "best_metric_name")} {(metric.ValueKind == JsonValueKind.Number ? metric.GetDouble().ToString("F4") : "미측정")}",
                    Text(row, "best_csv"), row);
            }).ToArray();
            Runs.SelectedIndex = 0;
            Note.Text = string.Join(Environment.NewLine, history.GetProperty("issues").EnumerateArray().Take(3).Select(item => item.GetString()));
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private void SelectRun(object sender, SelectionChangedEventArgs e)
    {
        Chart.Children.Clear();
        if (Runs.SelectedItem is not Run run)
        {
            Csv.IsEnabled = false;
            return;
        }
        Csv.IsEnabled = File.Exists(run.CsvPath);
        var data = run.Data;
        ClassMetrics.Text = data.TryGetProperty("eval_results", out var metrics) && metrics.ValueKind == JsonValueKind.Object
            ? JsonSerializer.Serialize(metrics, Pretty) : "저장된 클래스별 지표가 없습니다.";
        Configuration.Text = JsonSerializer.Serialize(data.GetProperty("config_snapshot"), Pretty);
        Metrics.ItemsSource = data.GetProperty("metrics_history").EnumerateObject()
            .Where(item => item.Name != "epoch" && item.Value.ValueKind == JsonValueKind.Array)
            .Select(item => item.Name).OrderBy(name => name == "val_loss" ? 0 : 1).ToArray();
        Metrics.SelectedIndex = 0;
    }

    private void SelectMetric(object sender, SelectionChangedEventArgs e)
    {
        if (Chart is null) return;
        Chart.Children.Clear();
        if (Runs.SelectedItem is not Run run || Metrics.SelectedItem is not string name) return;
        var measures = run.Data.GetProperty("metrics_history").GetProperty(name).EnumerateArray().ToArray();
        var finite = measures.Where(row => row.ValueKind == JsonValueKind.Number).Select(row => row.GetDouble()).ToArray();
        if (finite.Length == 0) return;
        double min = finite.Min(), max = finite.Max();
        Chart.Children.Add(new Line { X1 = 52, X2 = 52, Y1 = 14, Y2 = 155, Stroke = Brushes.LightSlateGray });
        Chart.Children.Add(new Line { X1 = 52, X2 = 648, Y1 = 155, Y2 = 155, Stroke = Brushes.LightSlateGray });
        Label(max.ToString("G4"), 2, 9);
        Label(min.ToString("G4"), 2, 137);
        var line = new Polyline { Stroke = Brushes.Teal, StrokeThickness = 2 };
        for (int index = 0; index < measures.Length; index++)
        {
            if (measures[index].ValueKind != JsonValueKind.Number)
            {
                Chart.Children.Add(line);
                line = new Polyline { Stroke = Brushes.Teal, StrokeThickness = 2 };
                continue;
            }
            double x = 54 + index * 590.0 / Math.Max(1, measures.Length - 1);
            double y = max > min ? 149 - (measures[index].GetDouble() - min) / (max - min) * 130 : 80;
            line.Points.Add(new Point(x, y));
            var point = new Ellipse { Width = 5, Height = 5, Fill = Brushes.Teal };
            Canvas.SetLeft(point, x - 2.5); Canvas.SetTop(point, y - 2.5);
            Chart.Children.Add(point);
        }
        Chart.Children.Add(line);
    }

    private void Label(string text, double x, double y)
    {
        var label = new TextBlock { Text = text, FontSize = 11 };
        Canvas.SetLeft(label, x); Canvas.SetTop(label, y);
        Chart.Children.Add(label);
    }

    private void OpenCsv(object sender, RoutedEventArgs e)
    {
        if (Runs.SelectedItem is Run run && File.Exists(run.CsvPath)) Open(run.CsvPath);
    }

    private async void OpenTracking(object sender, RoutedEventArgs e)
    {
        Tracking.IsEnabled = false;
        Note.Text = "MLflow에 학습 기록을 동기화하고 있습니다.";
        try
        {
            var state = await workspace.RequestAsync("mlflow_start", new { project_path = workspace.ProjectPath });
            var deadline = DateTime.UtcNow.AddSeconds(90);
            while (Text(state, "status") == "starting" && DateTime.UtcNow < deadline)
            {
                await Task.Delay(300, closed.Token);
                state = await workspace.RequestAsync("mlflow_status");
            }
            if (Text(state, "status") != "ready")
                throw new InvalidOperationException(Text(state, "error") is { Length: > 0 } error ? error : "MLflow 시작 시간을 초과했습니다.");
            var url = new Uri(Text(state, "url"));
            if (url.Scheme != Uri.UriSchemeHttp || url.Host != "127.0.0.1")
                throw new InvalidDataException("MLflow 로컬 URL을 확인할 수 없습니다.");
            Open(url.AbsoluteUri);
            Note.Text = "MLflow를 열었습니다.";
        }
        catch (OperationCanceledException) when (closed.IsCancellationRequested) { }
        catch (Exception error) { Note.Text = error.Message; }
        finally { Tracking.IsEnabled = true; }
    }

    private void Open(string destination)
    {
        try { Process.Start(new ProcessStartInfo(destination) { UseShellExecute = true }); }
        catch (Exception error) { Note.Text = error.Message; }
    }
    private static string Text(JsonElement row, string key) => row.TryGetProperty(key, out var value) &&
        value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";
}
