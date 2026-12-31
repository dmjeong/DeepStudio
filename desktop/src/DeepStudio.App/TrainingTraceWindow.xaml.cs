using System.Collections.ObjectModel;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Threading;

namespace DeepStudio.App;

public partial class TrainingTraceWindow : Window
{
    private record Run(string Folder, string Label);
    private record Feature(int Epoch, string Phase, int Batch, string Name, string Shape,
        double? Mean, double? Variance, double? Zero, double? Gradient, string Finite);
    private readonly DispatcherTimer timer = new() { Interval = TimeSpan.FromSeconds(2) };
    private readonly ObservableCollection<string> messages = [];
    private readonly ObservableCollection<Feature> features = [];
    private readonly string root;
    private long offset;
    private DateTime lastWrite;
    private bool reading, finished;
    private string? selected;
    private int revision;

    internal TrainingTraceWindow(string project, bool layers)
    {
        InitializeComponent();
        root = Path.Combine(Path.GetDirectoryName(project)!, "training_logs", Path.GetFileName(project));
        Logs.ItemsSource = messages;
        Layers.ItemsSource = features;
        Pages.SelectedIndex = layers ? 1 : 0;
        timer.Tick += async (_, _) =>
        {
            if (Follow.IsChecked != true) return;
            if (Runs.Items.Count == 0 || (Runs.SelectedIndex == 0 && finished))
            {
                await SelectLatestAsync(onlyIfChanged: true);
            }
            else await LoadAsync();
        };
        Loaded += async (_, _) =>
        {
            await SelectLatestAsync();
            if (IsLoaded) timer.Start();
        };
        Closed += (_, _) => { timer.Stop(); ++revision; };
    }

    private static string Text(JsonElement value, string key) =>
        value.ValueKind == JsonValueKind.Object && value.TryGetProperty(key, out var field) ? field.ToString() : "";
    private static double? Number(JsonElement value, string key) =>
        value.ValueKind == JsonValueKind.Object && value.TryGetProperty(key, out var field) &&
        field.ValueKind == JsonValueKind.Number && field.TryGetDouble(out var v) ? v : null;

    private static JsonElement Header(string folder)
    {
        using var file = new FileStream(Path.Combine(folder, "run.json"), FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        return JsonSerializer.Deserialize<JsonElement>(file);
    }

    private async Task SelectLatestAsync(bool onlyIfChanged = false)
    {
        try
        {
            var stamp = Directory.GetLastWriteTimeUtc(root);
            if (onlyIfChanged && lastWrite == stamp) return;
            var runs = await Task.Run(() =>
            {
                List<Run> items = [];
                if (Directory.Exists(root))
                    foreach (var folder in Directory.EnumerateDirectories(root, "*", new EnumerationOptions { AttributesToSkip = FileAttributes.ReparsePoint }))
                    {
                        if (!Guid.TryParseExact(Path.GetFileName(folder), "N", out _)) continue;
                        try
                        {
                            var h = Header(folder);
                            var model = h.GetProperty("config").GetProperty("model");
                            items.Add(new(folder, $"{Text(h, "started_at")} · {Text(model, "model_id")} · {Text(h, "status")}"));
                        }
                        catch (Exception e) when (e is IOException or JsonException or KeyNotFoundException or InvalidOperationException)
                        { items.Add(new(folder, $"기록 확인 필요 · {Path.GetFileName(folder)}")); }
                    }
                return items.OrderByDescending(x => char.IsAsciiDigit(x.Label[0]))
                    .ThenByDescending(x => x.Label, StringComparer.Ordinal).ToList();
            });
            lastWrite = stamp;
            Runs.ItemsSource = runs;
            if (runs.Count == 0) Info.Text = "아직 이 프로젝트에 학습 기록이 없습니다.";
            else Runs.SelectedIndex = 0;
        }
        catch (Exception e) { Info.Text = e.Message; }
    }

    private async void Refresh(object sender, RoutedEventArgs e) => await SelectLatestAsync();

    private async void ChangeRun(object sender, SelectionChangedEventArgs e)
    {
        ++revision;
        selected = (Runs.SelectedItem as Run)?.Folder;
        messages.Clear();
        features.Clear();
        offset = 0;
        finished = reading = false;
        await LoadAsync();
    }

    private static void Parse(string line, List<string> logs, List<Feature> rows)
    {
        using var doc = JsonDocument.Parse(line);
        var entry = doc.RootElement;
        var args = entry.GetProperty("args");
        string kind = Text(entry, "event");
        if (kind != "layer_debug")
        {
            string content = args.GetArrayLength() == 1 ? args[0].ToString() : args.ToString();
            logs.Add($"{Text(entry, "time")}   {kind}    {content}");
            return;
        }
        var snap = args[0];
        foreach (var layer in snap.GetProperty("layers").EnumerateObject())
        {
            var data = layer.Value;
            if (!data.TryGetProperty("output", out var value)) data.TryGetProperty("eval_output", out value);
            data.TryGetProperty("gradient", out var gradient);
            rows.Add(new(snap.GetProperty("epoch").GetInt32(), Text(snap, "phase") == "validation" ? "Val" : "Train",
                snap.GetProperty("batch").GetInt32(), layer.Name, Text(value, "shape"), Number(value, "mean"),
                Number(value, "variance"), Number(value, "zero_fraction"), Number(gradient, "norm"), Text(value, "finite")));
        }
    }

    private static (List<string> Logs, List<Feature> Rows, long Next, bool Done, string Status) Read(string folder, long start)
    {
        var h = Header(folder);
        string status = Text(h, "status");
        bool done = status != "unclosed";
        List<string> logs = [];
        List<Feature> rows = [];
        string file = Path.Combine(folder, "events.jsonl");
        if (File.Exists(file))
        {
            using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            stream.Position = start;
            using var reader = new StreamReader(stream, Encoding.UTF8);
            long length = stream.Length;
            while (start < length && reader.ReadLine() is string line)
            {
                // Python writes UTF-8, LF only. Retry an incomplete final line on the next tick.
                long next = start + Encoding.UTF8.GetByteCount(line) + 1;
                if (next > length) break;
                try { Parse(line, logs, rows); }
                catch (Exception e) when (e is JsonException or InvalidOperationException or KeyNotFoundException or IndexOutOfRangeException or FormatException)
                { logs.Add($"읽지 못한 이벤트 ({start}) · {e.Message}"); }
                start = next;
            }
        }
        if (done)
        {
            foreach (string key in new[] { "error", "journal_error", "console_error" })
                if (Text(h, key) is { Length: > 0 } error) logs.Add(error);
            var console = Path.Combine(folder, "console.log");
            if (File.Exists(console)) logs.AddRange(File.ReadLines(console).Select(line => $"console    {line}"));
        }
        return (logs, rows, start, done, status);
    }

    private async Task LoadAsync()
    {
        if (reading || finished || selected is not string folder) return;
        int stamp = revision;
        long from = offset;
        reading = true;
        try
        {
            var delta = await Task.Run(() => Read(folder, from));
            if (stamp != revision) return;
            offset = delta.Next;
            finished = delta.Done;
            foreach (var message in delta.Logs) messages.Add(message);
            foreach (var row in delta.Rows) features.Add(row);
            if (Follow.IsChecked == true && delta.Logs.Count > 0 && Logs.Items.Count > 0)
                Logs.ScrollIntoView(Logs.Items[Logs.Items.Count - 1]);
            var status = delta.Status switch
            {
                "unclosed" => "기록 중 또는 종료 기록 없음", "completed" => "완료", "failed" => "실패",
                "cancelled" => "중지", _ => delta.Status
            };
            Info.Text = $"{status}    ·    로그 {messages.Count:N0}    ·    레이어 기록 {features.Count:N0}    ·    {folder}";
        }
        catch (Exception e) { if (revision == stamp) Info.Text = e.Message; }
        finally { if (revision == stamp) reading = false; }
    }

    private void Search(object sender, TextChangedEventArgs e)
    {
        if (Logs is null || Layers is null) return;
        string text = Query.Text.Trim();
        Logs.Items.Filter = value => value.ToString()!.Contains(text, StringComparison.OrdinalIgnoreCase);
        Layers.Items.Filter = value => value is Feature row && $"{row.Name} {row.Phase}".Contains(text, StringComparison.OrdinalIgnoreCase);
    }

    private void Copy(object sender, RoutedEventArgs e)
    {
        var items = Pages.SelectedIndex == 0 ? Logs.SelectedItems : Layers.SelectedItems;
        if (items.Count == 0) return;
        try { Clipboard.SetText(string.Join(Environment.NewLine, items.Cast<object>())); }
        catch (System.Runtime.InteropServices.COMException ex) { Info.Text = ex.Message; }
    }

    internal async Task VerifyJournalAsync(int epochs)
    {
        Show();
        try
        {
            using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            while (!finished && !timeout.IsCancellationRequested) await Task.Delay(50);
            if (!finished || !messages.Any(line => line.Contains("입력 정규화 · train")) ||
                features.Where(r => r.Phase == "Train").Select(r => r.Epoch).Distinct().Count() != epochs ||
                !features.Any(r => r.Phase == "Val" && r.Gradient is null))
                throw new InvalidDataException($"학습 기록 누락 · {messages.Count} messages, {features.Count} rows, {epochs} epochs. {Info.Text}");
            Query.Text = "입력 정규화";
            if (Logs.Items.Count == 0 || Layers.Items.Count != 0) throw new InvalidDataException("로그 검색 오류");
            Query.Text = features[0].Name;
            if (Layers.Items.Count == 0) throw new InvalidDataException("레이어 검색 오류");
        }
        finally { Close(); }
    }
}
