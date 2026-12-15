using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class TrainingHistoryWindow : Window
{
    private sealed record Run(string Id, string Job, string Model, string Date, string Status, int Best, string Metric,
        string CsvPath, string JournalPath, JsonElement Snapshot);
    private sealed record RunChoice(string Label, Run? Run);
    private sealed record MetricChoice(string Id, string Label);
    private sealed record ComparisonValue(string Label, string A, string B, string Delta, bool Same);
    private sealed record EpochValue(int Epoch, string A, string B, string TrainA, string TrainB);
    private sealed record Curve(Dictionary<int, double?> Points, Brush Color, bool Dashed, int Best);
    private readonly Workspace workspace;
    private readonly string project;
    private readonly CancellationTokenSource closed = new();
    private static readonly JsonSerializerOptions Pretty = new() { WriteIndented = true,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    private ComparisonValue[] settings = [];
    private JsonElement[] analysis = [];
    private int analysisRevision;
    private bool loading;

    internal TrainingHistoryWindow(Workspace workspace)
    {
        this.workspace = workspace;
        project = workspace.ProjectPath;
        InitializeComponent();
        Loaded += Load;
        Closed += (_, _) => closed.Cancel();
    }

    private async void Load(object sender, RoutedEventArgs e) => await LoadHistoryAsync();

    internal async Task VerifyAsync(string csvPath)
    {
        await LoadHistoryAsync();
        if (analysis.Length != 2 || EpochValues.Items.Count == 0 || ClassMetrics.Items.Count == 0 || !JournalB.IsEnabled)
            throw new InvalidOperationException("두 학습 실행의 에폭·Best 지표·원문 로그를 확인하지 못했습니다.");
        var response = await workspace.RequestAsync("training_history_csv", new { project_path = project, path = csvPath });
        if (response.GetProperty("runs").GetInt32() != 2 || !File.Exists(csvPath))
            throw new InvalidOperationException("전체 에폭 CSV를 저장하지 못했습니다.");
    }

    private async Task LoadHistoryAsync()
    {
        try
        {
            var history = await workspace.RequestAsync("training_history", new { project_path = project });
            if (closed.IsCancellationRequested)
                return;
            var runs = history.GetProperty("runs").EnumerateArray().Select(row =>
            {
                var metric = row.GetProperty("best_metric");
                return new Run(Text(row, "run_id"), Text(row, "job_id"), Text(row, "model_name"), Text(row, "started_at"),
                    Text(row, "status"), row.GetProperty("best_epoch").GetInt32(),
                    $"{Text(row, "best_metric_name")} {(metric.ValueKind == JsonValueKind.Number ? metric.GetDouble().ToString("F4") : "미측정")}",
                    Text(row, "best_csv"), Text(row, "journal_path"), row.GetProperty("config_snapshot"));
            }).ToArray();
            loading = true;
            Runs.ItemsSource = runs;
            OtherRun.ItemsSource = new[] { new RunChoice("단일 실행 분석", null) }
                .Concat(runs.Select(run => new RunChoice($"{run.Model} · {run.Date} · {run.Id}", run))).ToArray();
            OtherRun.SelectedIndex = runs.Length > 1 ? 2 : 0;
            Runs.SelectedIndex = 0;
            loading = false;
            EpochCsv.IsEnabled = runs.Length > 0;
            Note.Text = string.Join(Environment.NewLine, history.GetProperty("issues").EnumerateArray().Take(3).Select(item => item.GetString()));
            await RefreshAnalysis();
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private async void SelectRun(object sender, SelectionChangedEventArgs e)
    {
        if (!loading)
            await RefreshAnalysis();
    }

    private async Task RefreshAnalysis()
    {
        if (Runs.SelectedItem is not Run first)
            return;
        var second = (OtherRun.SelectedItem as RunChoice)?.Run;
        if (second == first)
        {
            loading = true;
            OtherRun.SelectedIndex = 0;
            loading = false;
            second = null;
        }
        int revision = ++analysisRevision;
        var selected = (second is null ? new[] { first } : new[] { first, second })
            .Select(run => new { run_id = run.Id, job_id = run.Job }).ToArray();
        Csv.IsEnabled = File.Exists(first.CsvPath);
        JournalA.IsEnabled = Directory.Exists(first.JournalPath);
        JournalB.IsEnabled = Directory.Exists(second?.JournalPath);
        RawConfiguration.Text = $"A{Environment.NewLine}{JsonSerializer.Serialize(first.Snapshot, Pretty)}";
        if (second is not null)
            RawConfiguration.Text += $"{Environment.NewLine}{Environment.NewLine}B{Environment.NewLine}{JsonSerializer.Serialize(second.Snapshot, Pretty)}";
        Summary.Text = "선택한 실행의 학습 기록을 읽는 중입니다.";
        try
        {
            var result = await workspace.RequestAsync("training_history", new { project_path = project, selected });
            if (revision != analysisRevision || closed.IsCancellationRequested)
                return;
            analysis = result.GetProperty("comparison").EnumerateArray().ToArray();
            Summary.Text = string.Join(Environment.NewLine, analysis.Select((run, index) =>
                $"{(char)('A' + index)} · {Text(run, "summary")} · {Text(run, "scope")}"));
            JournalText.Text = string.Join(Environment.NewLine + Environment.NewLine, analysis.Select((run, index) =>
                $"{(char)('A' + index)} · 최근 로그{Environment.NewLine}{Text(run, "messages")}"));
            ClassMetrics.ItemsSource = ComparisonRows(result, "score_rows");
            settings = ComparisonRows(result, "setting_rows");
            ScoreB.Visibility = ScoreDelta.Visibility = ConfigurationB.Visibility = Visible(analysis.Length == 2);
            OnlyChanged.IsEnabled = analysis.Length == 2;
            FilterSettings();
            var metricLabels = result.GetProperty("metric_labels");
            var options = metricLabels.EnumerateObject().OrderBy(field => field.Name switch { "val_loss" => 0, "train_loss" => 1, _ => 2 })
                .ThenBy(field => field.Name).Select(field => new MetricChoice(field.Name, field.Value.GetString() ?? field.Name)).ToList();
            if (metricLabels.TryGetProperty("train_loss", out _) && metricLabels.TryGetProperty("val_loss", out _))
                options.Insert(0, new MetricChoice("", "학습·검증 손실 함께 보기"));
            string? metric = (Metrics.SelectedItem as MetricChoice)?.Id;
            Metrics.ItemsSource = options;
            Metrics.SelectedItem = options.FirstOrDefault(option => option.Id == metric) ?? options.FirstOrDefault();
            DrawCurves();
            Note.Text = string.Join(Environment.NewLine, result.GetProperty("issues").EnumerateArray().Take(3).Select(item => item.GetString()));
        }
        catch (Exception error)
        {
            if (revision == analysisRevision && !closed.IsCancellationRequested)
            {
                analysis = [];
                settings = [];
                ClassMetrics.ItemsSource = null;
                FilterSettings();
                Metrics.ItemsSource = null;
                JournalText.Text = "";
                Summary.Text = error.Message;
            }
        }
    }

    private static ComparisonValue[] ComparisonRows(JsonElement response, string key) =>
        response.GetProperty(key).EnumerateArray().Select(row =>
        {
            var values = row.GetProperty("values");
            return new ComparisonValue(Text(row, "label"), values[0].GetString() ?? "", values.GetArrayLength() > 1 ? values[1].GetString() ?? "" : "",
                Text(row, "delta"), row.TryGetProperty("same", out var same) && same.GetBoolean());
        }).ToArray();

    private void FilterSettings(object? sender = null, RoutedEventArgs? e = null)
    {
        if (Configuration is not null)
            Configuration.ItemsSource = settings.Where(row => !(analysis.Length == 2 && OnlyChanged.IsChecked == true && row.Same)).ToArray();
    }

    private static Visibility Visible(bool show) => show ? Visibility.Visible : Visibility.Collapsed;

    private void SelectMetric(object sender, SelectionChangedEventArgs e) => DrawCurves();

    private static Dictionary<int, double?> Points(JsonElement run, string name) =>
        run.GetProperty("series").TryGetProperty(name, out var points)
            ? points.EnumerateArray().ToDictionary(point => point[0].GetInt32(), point =>
                point[1].ValueKind == JsonValueKind.Number ? (double?)point[1].GetDouble() : null)
            : [];

    private void DrawCurves()
    {
        if (Chart is null || EpochValues is null)
            return;
        Chart.Children.Clear();
        EpochValues.ItemsSource = null;
        if (Metrics.SelectedItem is not MetricChoice metric || analysis.Length == 0)
        {
            Legend.Text = "기록된 에폭별 지표가 없습니다.";
            return;
        }
        bool bothLosses = metric.Id.Length == 0;
        bool compare = analysis.Length == 2;
        string name = bothLosses ? "val_loss" : metric.Id;
        var a = Points(analysis[0], name);
        var b = compare ? Points(analysis[1], name) : [];
        var trainA = bothLosses ? Points(analysis[0], "train_loss") : [];
        var trainB = bothLosses && compare ? Points(analysis[1], "train_loss") : [];
        var epochs = a.Keys.Concat(b.Keys).Concat(trainA.Keys).Concat(trainB.Keys).Distinct().Order().ToArray();
        ColumnA.Header = bothLosses ? "A · 검증" : "A";
        ColumnB.Header = bothLosses ? "B · 검증" : "B";
        ColumnB.Visibility = Visible(compare);
        ColumnTrainA.Visibility = Visible(bothLosses);
        ColumnTrainB.Visibility = Visible(bothLosses && compare);
        EpochValues.ItemsSource = epochs.Select(epoch => new EpochValue(epoch, Format(a, epoch), Format(b, epoch),
            Format(trainA, epoch), Format(trainB, epoch))).ToArray();
        Legend.Text = "가로축 · 에폭 | A 청록" + (compare ? " · B 자주" : "") + (bothLosses ? " | 학습 손실 점선" : "") + " | ◆ Best";
        var values = a.Values.Concat(b.Values).Concat(trainA.Values).Concat(trainB.Values).OfType<double>().ToArray();
        if (values.Length == 0)
            return;
        double min = values.Min(), max = values.Max();
        Chart.Children.Add(new Line { X1 = 52, X2 = 52, Y1 = 14, Y2 = 155, Stroke = Brushes.LightSlateGray });
        Chart.Children.Add(new Line { X1 = 52, X2 = 648, Y1 = 155, Y2 = 155, Stroke = Brushes.LightSlateGray });
        Label(max.ToString("G4"), 2, 9);
        if (max != min) Label(min.ToString("G4"), 2, 137);
        Label(epochs[0].ToString(), 54, 157);
        if (epochs.Length > 1) Label(epochs[^1].ToString(), 620, 157);
        Curve[] curves = [new(a, Brushes.Teal, false, analysis[0].GetProperty("best_epoch").GetInt32()),
                          new(trainA, Brushes.Teal, true, -1),
                          new(b, Brushes.DarkMagenta, false, compare ? analysis[1].GetProperty("best_epoch").GetInt32() : -1),
                          new(trainB, Brushes.DarkMagenta, true, -1)];
        foreach (var curve in curves)
        {
            var line = NewLine(curve);
            foreach (int epoch in epochs)
            {
                if (curve.Points.GetValueOrDefault(epoch) is not double value)
                {
                    if (line.Points.Count > 0)
                    {
                        Chart.Children.Add(line);
                        line = NewLine(curve);
                    }
                    continue;
                }
                double x = epochs.Length == 1 ? 349 : 54 + (epoch - epochs[0]) * 590.0 / (epochs[^1] - epochs[0]);
                double y = max > min ? 149 - (value - min) / (max - min) * 130 : 80;
                line.Points.Add(new Point(x, y));
                Shape point = epoch == curve.Best
                    ? new Polygon { Points = [new(4, 0), new(8, 4), new(4, 8), new(0, 4)] }
                    : new Ellipse { Width = 4, Height = 4 };
                double offset = epoch == curve.Best ? 4 : 2;
                point.Fill = curve.Color;
                Canvas.SetLeft(point, x - offset);
                Canvas.SetTop(point, y - offset);
                Chart.Children.Add(point);
            }
            if (line.Points.Count > 0) Chart.Children.Add(line);
        }
    }

    private static Polyline NewLine(Curve curve) => new() { Stroke = curve.Color, StrokeThickness = 1.75,
        StrokeDashArray = curve.Dashed ? new DoubleCollection([4, 3]) : null };

    private static string Format(Dictionary<int, double?> values, int epoch) => values.GetValueOrDefault(epoch)?.ToString("G6") ?? "—";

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

    private async void SaveEpochCsv(object sender, RoutedEventArgs e)
    {
        var dialog = new SaveFileDialog { Filter = "CSV (*.csv)|*.csv", DefaultExt = ".csv", FileName = "training_history.csv" };
        if (dialog.ShowDialog(this) != true)
            return;
        EpochCsv.IsEnabled = false;
        try
        {
            var result = await workspace.RequestAsync("training_history_csv", new { project_path = project, path = dialog.FileName });
            Note.Text = $"{result.GetProperty("runs").GetInt32()}개 실행의 전체 에폭과 학습 설정을 저장했습니다.";
        }
        catch (Exception error) { Note.Text = error.Message; }
        finally { EpochCsv.IsEnabled = true; }
    }

    private void OpenJournal(object sender, RoutedEventArgs e)
    {
        var run = sender == JournalA ? Runs.SelectedItem as Run : (OtherRun.SelectedItem as RunChoice)?.Run;
        if (run is not null && Directory.Exists(run.JournalPath))
            Open(run.JournalPath);
    }

    private async void OpenTracking(object sender, RoutedEventArgs e)
    {
        Tracking.IsEnabled = false;
        Note.Text = "MLflow에 학습 기록을 동기화하고 있습니다.";
        try
        {
            await LaunchTrackingAsync(workspace, project, closed.Token);
            Note.Text = "MLflow를 열었습니다.";
        }
        catch (OperationCanceledException) when (closed.IsCancellationRequested) { }
        catch (Exception error) { Note.Text = error.Message; }
        finally { Tracking.IsEnabled = true; }
    }

    internal static async Task LaunchTrackingAsync(Workspace workspace, string project, CancellationToken cancellation)
    {
        var state = await workspace.RequestAsync("mlflow_start", new { project_path = project });
        var deadline = DateTime.UtcNow.AddSeconds(90);
        while (Text(state, "status") == "starting" && DateTime.UtcNow < deadline)
        {
            await Task.Delay(300, cancellation);
            state = await workspace.RequestAsync("mlflow_status");
        }
        if (Text(state, "status") != "ready")
            throw new InvalidOperationException(Text(state, "error") is { Length: > 0 } error ? error : "MLflow 시작 시간을 초과했습니다.");
        var url = new Uri(Text(state, "url"));
        if (url.Scheme != Uri.UriSchemeHttp || url.Host != "127.0.0.1")
            throw new InvalidDataException("MLflow 로컬 URL을 확인할 수 없습니다.");
        cancellation.ThrowIfCancellationRequested();
        Process.Start(new ProcessStartInfo(url.AbsoluteUri) { UseShellExecute = true });
    }

    private void Open(string destination)
    {
        try { Process.Start(new ProcessStartInfo(destination) { UseShellExecute = true }); }
        catch (Exception error) { Note.Text = error.Message; }
    }
    private static string Text(JsonElement row, string key) => row.TryGetProperty(key, out var value) &&
        value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";
}
