using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Media;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ModelAnalysisPage : UserControl
{
    private static readonly Brush[] Palette = [
        Brushes.SlateBlue, Brushes.Teal, Brushes.Chocolate, Brushes.MediumVioletRed, Brushes.RoyalBlue, Brushes.OliveDrab
    ];
    private readonly record struct Key(string Job, string Id);
    private sealed record Run(Key Key, string Model, string Started, string Status, int Best, string Criterion,
        double? SelectedValue, Dictionary<string, double?> Metrics, double? Seconds, string Scope, string Split)
    {
        public string Time => Started.Replace('T', ' ').Split('.')[0];
        public string State => Status switch
        {
            "completed" => "완료", "cancelled" => "중지", "failed" => "실패", "running" => "진행 중",
            "unclosed" => "종료 미확인", _ => Status
        };
        public string Tooltip => $"{Model}  ·  {Time}\n{Key.Id}\n{Scope}";
        public double? Value(string key) => Metrics.GetValueOrDefault(key);
    }

    private sealed record Choice(Run Run, int Slot, string Detail)
    {
        public bool Chosen => Slot >= 0;
        public string Name => Run.Model;
        public string Tooltip => Run.Tooltip;
        public string Letter => Chosen ? ((char)('A' + Slot)).ToString() : "";
        public string Title => $"{Letter}  ·  {Name}";
        public Brush Color => Chosen ? Palette[Slot] : Brushes.White;
        public Brush Edge => Chosen ? Color : Brushes.LightSlateGray;
        public string Time => $"{Run.Time}   ·   {Run.State}";
    }
    private sealed record Metric(string Id, string Title);
    private sealed record SheetRow(string Label, string[] Cells);
    private sealed record BoardRow(Choice Choice, double? RawScore, double? RawDelta, bool Baseline)
    {
        public string Letter => Choice.Letter;
        public string Name => Choice.Name;
        public Brush Color => Choice.Color;
        public string Tooltip => Choice.Tooltip;
        public int EpochNumber => Choice.Run.Best;
        public string Epoch => EpochNumber > 0 ? EpochNumber.ToString() : "—";
        public string Score => Number(RawScore);
        public string Delta => Baseline ? "기준" : Difference(RawDelta);
        public double? RawLoss => Choice.Run.Value("val_loss");
        public string Loss => Number(RawLoss);
        public double? Seconds => Choice.Run.Seconds;
        public string Duration => Seconds is double t ? $"{t:N1}초" : "—";
    }

    private Workspace? workspace;
    private string project = "";
    private Run[] history = [];
    private readonly List<Run> selected = [];
    private Dictionary<string, string> labels = [], directions = [];
    private string preferred = "", issues = "";
    private JsonElement? comparison;
    private int generation;
    private bool updating, loadingHistory, savingHistory;
    private CancellationTokenSource? trackingRequest;

    public ModelAnalysisPage()
    {
        InitializeComponent();
        ContentArea.SizeChanged += (_, _) => Scoreboard.MaxHeight = Math.Clamp(ContentArea.ActualHeight * .325, 86, 246);
        IsVisibleChanged += (_, _) => { if (!IsVisible) trackingRequest?.Cancel(); };
    }

    internal void Attach(Workspace context)
    {
        workspace = context;
        context.ProjectLoaded += () =>
        {
            Reset();
            if (IsVisible && context.CanEdit) _ = ActivateAsync();
        };
        context.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName is not (nameof(Workspace.IsBusy) or nameof(Workspace.Connected))) return;
            if (!context.CanEdit)
            {
                ++generation;
                trackingRequest?.Cancel();
                UpdateAvailability();
                Note.Text = "작업이 끝나면 기록을 다시 불러옵니다.";
            }
            else if (IsVisible && !experimentBusy) _ = ActivateAsync();
        };
        Reset();
    }

    private void Reset()
    {
        ++generation;
        trackingRequest?.Cancel();
        project = "";
        history = [];
        OlderRuns.Visibility = Visibility.Collapsed;
        ExperimentStatus.Text = "";
        loadingHistory = false;
        selected.Clear();
        labels.Clear();
        directions.Clear();
        issues = "";
        updating = true;
        Search.Clear();
        Filter.SelectedIndex = 0;
        RunCount.Text = Note.Text = "";
        RunList.ItemsSource = null;
        SelectedCount.Text = "0 / 6";
        ScoreMetric.ItemsSource = Reference.ItemsSource = Scoreboard.ItemsSource = null;
        Tabs.SelectedIndex = 0;
        ClearDetails();
        LogView.SelectedIndex = 0;
        OnlyChanges.IsChecked = ShowDelta.IsChecked = false;
        updating = false;
        ShowEmpty("프로젝트를 먼저 여세요.", "현재 프로젝트에 저장된 학습 기록을 비교합니다.");
        UpdateAvailability();
    }

    private void UpdateAvailability()
    {
        bool ready = workspace?.CanEdit == true && project.Length > 0 && !experimentBusy;
        ReplayTools.IsEnabled = EvaluateTools.IsEnabled = ready && !loadingHistory && comparison.HasValue;
        OlderRuns.IsEnabled = ready && !loadingHistory;
        ExperimentCancel.Visibility = experimentBusy ? Visibility.Visible : Visibility.Collapsed;
        Refresh.IsEnabled = workspace?.CanEdit == true && !experimentBusy;
        Tracking.IsEnabled = ready && trackingRequest is null;
        EpochCsv.IsEnabled = ready && !savingHistory && history.Length > 0;
        SelectionTools.IsEnabled = RunList.IsEnabled = ready && !loadingHistory;
        SaveReport.IsEnabled = ready && !loadingHistory && comparison.HasValue;
    }

    private void ShowEmpty(string title, string detail)
    {
        ContentArea.Visibility = Visibility.Collapsed;
        Empty.Visibility = Visibility.Visible;
        EmptyTitle.Text = title;
        EmptyText.Text = detail;
    }

    private static string Text(JsonElement cell, string key) =>
        cell.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";
    private static double? Numeric(JsonElement value) =>
        value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out var n) && double.IsFinite(n) ? n : null;
    private static string Number(double? value) => value?.ToString("G6", CultureInfo.InvariantCulture) ?? "—";
    private static string Difference(double? delta) => delta > 0 ? "+" + Number(delta) : Number(delta);
    private static string Issues(JsonElement result) => string.Join("   ·   ",
        result.GetProperty("issues").EnumerateArray().Take(3).Select(i => i.GetString()));
    private static Dictionary<string, string> Map(JsonElement source, string key) =>
        source.GetProperty(key).EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString() ?? p.Name);
    private string Label(string key) => labels.GetValueOrDefault(key, key);
    private static Run Parse(JsonElement row) => new(
        new(Text(row, "job_id"), Text(row, "run_id")), Text(row, "model_name"), Text(row, "started_at"),
        Text(row, "status"), row.GetProperty("best_epoch").GetInt32(), Text(row, "best_metric_name"),
        Numeric(row.GetProperty("best_metric")), row.GetProperty("metrics").EnumerateObject()
            .ToDictionary(m => m.Name, m => Numeric(m.Value)), Numeric(row.GetProperty("seconds")),
        Text(row, "scope"), Text(row, "dataset_key"));

    private async void Reload(object sender, RoutedEventArgs e) => await ActivateAsync();

    private async void ReadMore(object sender, RoutedEventArgs e) => await LoadHistoryAsync(true);

    internal Task ActivateAsync() => LoadHistoryAsync(false);

    private async Task LoadHistoryAsync(bool append)
    {
        if (workspace is null || experimentBusy) return;
        if (project != workspace.ProjectPath) Reset();
        project = workspace.ProjectPath;
        UpdateAvailability();
        if (project.Length == 0) return;
        if (!workspace.CanEdit)
        {
            ShowEmpty("학습 기록을 기다리고 있습니다.", "작업이 끝나면 자동으로 갱신합니다.");
            return;
        }
        int stamp = ++generation;
        var previous = selected.Select(r => r.Key).ToArray();
        bool first = history.Length == 0;
        Note.Text = "프로젝트의 학습 기록을 불러오는 중입니다.";
        loadingHistory = true;
        UpdateAvailability();
        try
        {
            var result = await workspace.RequestAsync("training_history", new { project_path = project, overview = true, offset = append ? history.Length : 0 });
            if (stamp != generation) return;
            issues = Issues(result);
            if (!append) { labels.Clear(); directions.Clear(); }
            foreach (var pair in Map(result, "metric_labels")) labels[pair.Key] = pair.Value;
            foreach (var pair in Map(result, "directions")) directions[pair.Key] = pair.Value;
            preferred = Text(result, "primary_metric");
            var page = result.GetProperty("runs").EnumerateArray().Select(Parse).ToArray();
            history = append ? history.Concat(page).DistinctBy(r => r.Key).ToArray() : page;
            selected.Clear();
            foreach (var key in previous)
                if (history.FirstOrDefault(row => row.Key == key) is { } match) selected.Add(match);
            if (first || previous.Length > 0 && selected.Count == 0)
            {
                selected.AddRange(Representatives(history));
                if (selected.Count < 2)
                    selected.AddRange(history.Where(r => !selected.Contains(r) && r.Status == "completed").Take(2 - selected.Count));
                if (selected.Count == 0) selected.AddRange(history.Take(1));
            }
            int total = result.GetProperty("total").GetInt32();
            OlderRuns.Visibility = total > history.Length ? Visibility.Visible : Visibility.Collapsed;
            RunCount.Text = $"{history.Select(r => r.Model).Distinct().Count()}개 모델  ·  " +
                (total > history.Length ? $"전체 {total:N0}회 중 최근 {history.Length}회" : $"학습 {history.Length}회");
            loadingHistory = false;
            await SelectionChangedAsync();
        }
        catch (Exception error)
        {
            if (stamp != generation) return;
            Reset();
            ShowEmpty("학습 기록을 읽을 수 없습니다.", "작업 상태를 확인한 뒤 새로 고침을 누르세요.");
            Note.Text = error.Message;
        }
    }

    private static IEnumerable<Run> Representatives(IEnumerable<Run> rows) =>
        rows.Where(r => r.Status == "completed" && r.Best > 0).DistinctBy(r => r.Model).Take(Palette.Length);

    private IEnumerable<Run> Filtered()
    {
        string needle = Search.Text.Trim();
        return history.Where(r => (r.Model.Contains(needle, StringComparison.OrdinalIgnoreCase) ||
            r.Key.Id.Contains(needle, StringComparison.OrdinalIgnoreCase)) && Filter.SelectedIndex switch
            {
                1 => r.Status == "completed",
                2 => r.Status is "cancelled" or "failed" or "unclosed",
                3 => selected.Contains(r),
                _ => true
            });
    }

    private Choice Pick(Run run) => new(run, selected.IndexOf(run), run.Best > 0
        ? $"Best {run.Best}   ·   {Label(run.Criterion)}  {Number(run.SelectedValue)}" : "Best 미기록");

    private void FilterChanged(object sender, RoutedEventArgs e)
    {
        if (RunList is null || updating) return;
        UpdateList();
        RunScroll.ScrollToHome();
    }
    private void UpdateList()
    {
        var rows = Filtered().Select(Pick).ToArray();
        RunList.ItemsSource = rows;
        SelectedCount.Text = $"{selected.Count} / {Palette.Length} 선택";
        NoMatches.Visibility = rows.Length == 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private async void ToggleRun(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { DataContext: Choice row } || workspace?.CanEdit != true) return;
        if (!selected.Remove(row.Run))
        {
            if (selected.Count == Palette.Length)
            {
                Note.Text = "최대 6개를 비교할 수 있습니다. 선택한 실행을 한 번 더 눌러 해제하세요.";
                return;
            }
            selected.Add(row.Run);
        }
        await SelectionChangedAsync();
    }

    private async void ClearSelection(object sender, RoutedEventArgs e)
    {
        selected.Clear();
        if (Filter.SelectedIndex == 3) Filter.SelectedIndex = 0;
        await SelectionChangedAsync();
    }

    private async void SelectPerModel(object sender, RoutedEventArgs e)
    {
        var runs = Representatives(Filtered()).ToList();
        if (runs.Count == 0)
        {
            Note.Text = "현재 목록에 Best가 저장된 완료 실행이 없습니다.";
            return;
        }
        selected.Clear();
        selected.AddRange(runs);
        await SelectionChangedAsync();
    }

    private string ScoreKey => (ScoreMetric.SelectedItem as Metric)?.Id ?? "";
    private int Baseline => Math.Max(0, Reference.SelectedIndex);

    private void ClearDetails()
    {
        comparison = null;
        SaveReport.IsEnabled = false;
        // A run without a series never fires ChangeCurve. Remove the old run names too.
        foreach (var grid in new[] { Scores, Settings, EpochTable })
        {
            grid.ItemsSource = null;
            grid.Columns.Clear();
        }
        CurveMetric.ItemsSource = null;
        Chart.SetCurves([]);
        LogRun.ItemsSource = null;
        Journal.IsEnabled = BestCsv.IsEnabled = false;
        Logs.Text = Legend.Text = "";
    }

    private async Task SelectionChangedAsync()
    {
        int stamp = ++generation;
        var reference = (Reference.SelectedItem as Choice)?.Run.Key;
        var logKey = (LogRun.SelectedItem as Choice)?.Run.Key;
        string metric = ScoreKey;
        var curve = (CurveMetric.SelectedItem as Metric)?.Id;
        ClearDetails();
        UpdateList();
        UpdateAvailability();
        if (workspace?.CanEdit != true || selected.Count == 0)
        {
            if (history.Length == 0)
                ShowEmpty("저장된 학습 실행이 없습니다.", "학습을 완료하고 프로젝트를 저장한 뒤 새로 고침을 누르세요.");
            else
                ShowEmpty("비교할 실행을 선택하세요.", "같은 모델의 여러 실행도 비교할 수 있습니다.");
            Note.Text = issues;
            return;
        }
        Empty.Visibility = Visibility.Collapsed;
        ContentArea.Visibility = Visibility.Visible;
        updating = true;
        try
        {
            Reference.ItemsSource = selected.Select(Pick).ToArray();
            Reference.SelectedIndex = Math.Max(0, selected.FindIndex(r => r.Key == reference));
            var available = selected.SelectMany(r => r.Metrics).Where(pair => pair.Value.HasValue)
                .Select(pair => pair.Key).Distinct().OrderBy(id => id == preferred ? 0 : id == "val_loss" ? 1 : 2)
                .ThenBy(id => id).Select(id => new Metric(id, Label(id) + (directions.GetValueOrDefault(id) switch
                {
                    "min" => "  ↓", "max" => "  ↑", _ => ""
                }))).ToArray();
            ScoreMetric.ItemsSource = available;
            ScoreMetric.SelectedItem = available.FirstOrDefault(m => m.Id == metric) ?? available.FirstOrDefault();
            OnlyChanges.IsEnabled = ShowDelta.IsEnabled = selected.Count > 1;
            if (selected.Count < 2) OnlyChanges.IsChecked = ShowDelta.IsChecked = false;
        }
        finally { updating = false; }
        UpdateBoard();
        Note.Text = "선택한 실행의 에폭과 클래스별 지표를 읽고 있습니다.";
        try
        {
            var keys = selected.Select(r => new { run_id = r.Key.Id, job_id = r.Key.Job }).ToArray();
            var result = await workspace.RequestAsync("training_history", new { project_path = project, selected = keys });
            if (stamp != generation) return;
            var data = result.GetProperty("comparison").EnumerateArray().ToArray();
            if (!data.Select(run => new Key(Text(run, "job_id"), Text(run, "run_id")))
                .SequenceEqual(selected.Select(run => run.Key)))
                throw new InvalidDataException("선택한 실행과 응답이 일치하지 않습니다. 새로 고침을 누르세요.");
            comparison = result;
            LogRun.ItemsSource = Reference.ItemsSource;
            LogRun.SelectedIndex = Math.Max(0, selected.FindIndex(r => r.Key == logKey));
            var options = Map(result, "metric_labels").OrderBy(pair => pair.Key switch { "val_loss" => 0, "train_loss" => 1, _ => 2 })
                .ThenBy(pair => pair.Key).Select(pair => new Metric(pair.Key, pair.Value)).ToList();
            if (options.Any(m => m.Id == "val_loss") && options.Any(m => m.Id == "train_loss"))
                options.Insert(1, new Metric(BothLosses, "학습 · 검증 손실 함께 보기"));
            CurveMetric.ItemsSource = options;
            CurveMetric.SelectedItem = options.FirstOrDefault(m => m.Id == curve) ?? options.FirstOrDefault();
            RefreshSheets();
            UpdateAvailability();
            Note.Text = Issues(result) is { Length: > 0 } warning ? warning : issues.Length > 0 ? issues :
                "각 실행이 저장한 Best 에폭의 값입니다. 기준 대비는 선택한 지표의 차이이며 기록이 없는 값은 — 로 표시합니다.";
        }
        catch (Exception error)
        {
            if (stamp != generation) return;
            ClearDetails();
            Note.Text = error.Message;
        }
    }

    private void ChangeScore(object sender, SelectionChangedEventArgs e)
    {
        if (!updating && selected.Count > 0) UpdateBoard();
    }
    private void ChangeReference(object sender, SelectionChangedEventArgs e)
    {
        if (updating || selected.Count == 0) return;
        UpdateBoard();
        RefreshSheets();
    }

    private IEnumerable<BoardRow> BoardRows()
    {
        int baseline = Baseline;
        double? target = selected[baseline].Value(ScoreKey);
        return selected.Select((row, i) => new BoardRow(Pick(row), row.Value(ScoreKey), row.Value(ScoreKey) - target, i == baseline));
    }

    private void UpdateBoard()
    {
        LossColumn.Visibility = ScoreKey == "val_loss" ? Visibility.Collapsed : Visibility.Visible;
        MetricColumn.Header = (ScoreMetric.SelectedItem as Metric)?.Title ?? "미기록";
        DeltaColumn.Header = $"{(char)('A' + Baseline)} 대비";
        foreach (var column in Scoreboard.Columns) column.SortDirection = null;
        Scoreboard.CanUserSortColumns = selected.All(r => r.Split.Length > 0) &&
            selected.Select(r => r.Split).Distinct().Count() == 1 && selected.Select(r => r.Scope).Distinct().Count() == 1;
        Scoreboard.ItemsSource = BoardRows().ToArray();
        ScopeNotice.Text = selected.Count == 1 ? selected[0].Scope :
            selected.Select(r => r.Scope).Distinct().Count() > 1 || selected.Where(r => r.Split.Length > 0).Select(r => r.Split).Distinct().Count() > 1
            ? "평가 조건이 다릅니다. ‘평가 조건 · 로그’에서 검증 경로와 클래스를 확인하세요."
            : selected.Any(r => r.Split.Length == 0)
                ? "검증 이미지의 동일 여부를 확인할 수 없습니다. ‘평가 조건 · 로그’에서 기록을 확인하세요."
                : "같은 검증 데이터로 평가한 실행입니다.";
    }

    private void SetSheet(DataGrid grid, string header, IEnumerable<SheetRow> rows, string[]? titles = null)
    {
        grid.Columns.Clear();
        var style = (Style)FindResource("Cell");
        grid.Columns.Add(new DataGridTextColumn
        {
            Header = header, Binding = new Binding("Label"), ElementStyle = style,
            Width = grid == EpochTable ? new DataGridLength(76) : new DataGridLength(220), MinWidth = 50
        });
        titles ??= selected.Select(r => Pick(r).Title).ToArray();
        for (int i = 0; i < titles.Length; i++)
            grid.Columns.Add(new DataGridTextColumn
            {
                Header = titles[i], Binding = new Binding($"Cells[{i}]"), ElementStyle = style,
                MinWidth = 130, Width = new DataGridLength(1, DataGridLengthUnitType.Star)
            });
        grid.FrozenColumnCount = 1;
        grid.ItemsSource = rows.ToArray();
    }

    private static string[] Values(JsonElement row) =>
        row.GetProperty("values").EnumerateArray().Select(v => v.GetString() ?? "—").ToArray();

    private SheetRow ScoreRow(JsonElement row)
    {
        var cells = Values(row);
        if (ShowDelta.IsChecked == true)
        {
            var numbers = row.GetProperty("numbers").EnumerateArray().Select(Numeric).ToArray();
            for (int i = 0; i < cells.Length; i++)
                cells[i] = i == Baseline ? $"기준  {cells[i]}" : Difference(numbers[i] - numbers[Baseline]);
        }
        return new(Text(row, "label"), cells);
    }

    private void SwitchDetails(object sender, RoutedEventArgs e) => RefreshSheets();

    private void RefreshSheets()
    {
        if (comparison is not { } result) return;
        SetSheet(Scores, "Best 지표 · 클래스", result.GetProperty("score_rows").EnumerateArray().Select(ScoreRow));
        var rows = result.GetProperty("setting_rows").EnumerateArray()
            .Where(row => OnlyChanges.IsChecked != true || !row.GetProperty("same").GetBoolean())
            .OrderBy(row => SettingOrder(Text(row, "label")))
            .Select(row => new SheetRow(SettingLabel(Text(row, "label")), Values(row)));
        SetSheet(Settings, "학습 설정", rows);
    }

    private static Dictionary<int, double?> Points(JsonElement run, string id)
    {
        Dictionary<int, double?> result = [];
        if (!run.TryGetProperty("series", out var series) || series.ValueKind != JsonValueKind.Object ||
            !series.TryGetProperty(id, out var points) || points.ValueKind != JsonValueKind.Array)
            return result;
        foreach (var pair in points.EnumerateArray())
        {
            if (pair.ValueKind != JsonValueKind.Array || pair.GetArrayLength() != 2 ||
                pair[0].ValueKind != JsonValueKind.Number || !pair[0].TryGetInt32(out int epoch) || epoch < 1)
                continue;
            result[epoch] = Numeric(pair[1]);
        }
        return result;
    }

    private const string BothLosses = "train+validation";

    private void ChangeCurve(object sender, SelectionChangedEventArgs e)
    {
        if (comparison is not { } result || CurveMetric.SelectedItem is not Metric metric) return;
        bool both = metric.Id == BothLosses;
        string[] keys = both ? ["val_loss", "train_loss"] : [metric.Id];
        var columns = result.GetProperty("comparison").EnumerateArray().SelectMany((run, i) =>
        {
            var choice = Pick(selected[i]);
            return keys.Select(key =>
            {
                bool train = both && key == "train_loss";
                string title = both ? $"{choice.Letter} · {(train ? "학습" : "검증")}" : choice.Title;
                var points = Points(run, key);
                var curve = new AnalysisCurve(title, choice.Color, choice.Run.Best,
                    points.Where(p => p.Value.HasValue).Select(p => (p.Key, p.Value!.Value)).ToArray(), train);
                return (curve, points);
            });
        }).ToArray();
        Chart.SetCurves(columns.Select(c => c.curve).ToArray());
        Legend.Text = (both ? "실선 검증   ┄  학습    ·    " : "") + "○  Best 에폭    ·    마우스를 올려 값을 비교하세요." +
            (Chart.SeriesCount < columns.Length ? $"    {columns.Length - Chart.SeriesCount}개 곡선 미기록" : "");
        SetSheet(EpochTable, "에폭", columns.SelectMany(c => c.points.Keys).Distinct().Order()
            .Select(epoch => new SheetRow(epoch.ToString(), columns.Select(c => Number(c.points.GetValueOrDefault(epoch))).ToArray())),
            columns.Select(c => c.curve.Label).ToArray());
    }

    private async void OpenTracking(object sender, RoutedEventArgs e)
    {
        if (workspace is null || trackingRequest is not null) return;
        using var request = new CancellationTokenSource();
        trackingRequest = request;
        Tracking.IsEnabled = false;
        Note.Text = "현재 프로젝트의 MLflow를 준비합니다.";
        try
        {
            await LaunchTrackingAsync(workspace, project, request.Token);
            Note.Text = "로컬 MLflow를 열었습니다.";
        }
        catch (OperationCanceledException) when (request.IsCancellationRequested) { }
        catch (Exception error) { if (!request.IsCancellationRequested) Note.Text = error.Message; }
        finally
        {
            trackingRequest = null;
            UpdateAvailability();
        }
    }

    private void ExportComparison(object sender, RoutedEventArgs e)
    {
        if (comparison is null) return;
        var dialog = new SaveFileDialog { FileName = "model-comparison.csv", Filter = "CSV (*.csv)|*.csv", DefaultExt = ".csv" };
        if (dialog.ShowDialog(Window.GetWindow(this)) != true || comparison is null) return;
        try
        {
            WriteComparison(dialog.FileName);
            Note.Text = $"비교한 실행 {selected.Count}개의 지표, 클래스별 결과, 학습 설정, 전체 에폭을 저장했습니다.  {dialog.FileName}";
        }
        catch (Exception error) { Note.Text = error.Message; }
    }
}
