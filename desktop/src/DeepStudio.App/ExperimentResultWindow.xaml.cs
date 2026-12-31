using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Media.Imaging;

namespace DeepStudio.App;

public partial class ExperimentResultWindow : Window
{
    private readonly JsonElement report;
    private readonly string directory;
    private readonly List<Row> current = [];
    private sealed record Row(int Index, string Image, string Truth, string Before, string After,
        string Change, List<string> Groups);
    private sealed record Filter(string Name, int Count)
    {
        public bool Enabled => Count > 0;
        public string Caption => $"{Name} {Count:N0}";
    }

    private static string Text(JsonElement value, string name) =>
        value.TryGetProperty(name, out var field) ? field.ToString() : "";
    private static string Number(JsonElement value, string name) =>
        value.TryGetProperty(name, out var field) && field.ValueKind == JsonValueKind.Number
            ? field.GetDouble().ToString("0.###") : "—";
    private static string Short(string value) => value[..Math.Min(10, value.Length)];

    internal ExperimentResultWindow(string path)
    {
        InitializeComponent();
        directory = Path.GetDirectoryName(path)!;
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        report = document.RootElement.Clone();
        var rows = report.GetProperty("rows");
        var models = report.GetProperty("models").EnumerateArray().Select((m, i) => new
        {
            Model = $"{i + 1} · {Text(m, "label")} · {Short(Text(m, "sha256"))}",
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
        string test = Text(report, "test_key");
        string identity = test.Length > 0 ? $"시험셋 {Short(test)}" : $"데이터 {Short(Text(report, "dataset_key"))}";
        string roi = report.TryGetProperty("roi", out var crop) && crop.ValueKind == JsonValueKind.Object
            ? $"중앙 {Text(crop, "width")}×{Text(crop, "height")}" : "원본 전체";
        Policy.Text = Text(report, "policy");
        Summary.Text = $"평가 {Short(Text(report, "id"))} · {identity} · {roi} · {Text(report, "threads")} 스레드   {Text(report, "paired_summary")}";
        Summary.ToolTip = path;
        Measures.ItemsSource = models;
        Base.ItemsSource = Candidate.ItemsSource = models.Select(m => m.Model).ToArray();
        Base.SelectedIndex = 0;
        Candidate.SelectedIndex = models.Length > 1 ? 1 : 0;
    }

    private static string Describe(JsonElement row)
    {
        string prediction = Text(row, "prediction");
        if (row.TryGetProperty("threshold", out _))
            prediction += $" · 점수 {Number(row, "score")} / 기준 {Number(row, "threshold")}";
        if (row.TryGetProperty("reason", out var reason)) return $"{prediction} · 평가 제외 ({reason})";
        var missed = string.Join(", ", row.GetProperty("missing").EnumerateArray().Select(v => v.ToString()));
        string falseCount = Text(row, "fp");
        return prediction + (missed.Length > 0 ? $" · 누락 {missed}" : "") +
               (falseCount == "0" ? "" : $" · 과검 {falseCount}");
    }

    // A single image can recover one instance and miss another. Never subtract aggregate FN counts.
    private static List<string> Groups(JsonElement a, JsonElement b, bool classify, bool single)
    {
        if (a.TryGetProperty("reason", out _) || b.TryGetProperty("reason", out _)) return ["평가 제외"];
        static HashSet<string> Missing(JsonElement point) =>
            point.GetProperty("missing").EnumerateArray().Select(v => v.ToString()).ToHashSet(StringComparer.Ordinal);
        var old = Missing(a);
        var now = Missing(b);
        int before = a.GetProperty("fp").GetInt32(), after = b.GetProperty("fp").GetInt32();
        if (old.Count == 0 && now.Count == 0 && before == 0 && after == 0) return [single ? "정답" : "둘 다 정답"];
        var groups = new List<string> { "오류 전체" };
        if (single) return groups;
        if (!now.IsSubsetOf(old)) groups.Add(classify ? "새 오답" : "새 미검");
        if (!old.IsSubsetOf(now)) groups.Add("회복");
        if (old.Overlaps(now)) groups.Add(classify ? "계속 오답" : "계속 미검");
        if (after > before) groups.Add(before == 0 ? "새 과검" : "기존 과검 증가");
        else if (after < before) groups.Add("과검 감소");
        else if (after > 0) groups.Add("과검 수 동일");
        return groups;
    }

    private void Changed(object sender, RoutedEventArgs e)
    {
        if (Base.SelectedIndex < 0 || Candidate.SelectedIndex < 0) return;
        bool classify = Text(report, "task") == "classify";
        bool single = Base.SelectedIndex == Candidate.SelectedIndex;
        current.Clear();
        int index = 0;
        foreach (var row in report.GetProperty("rows").EnumerateArray())
        {
            var values = row.GetProperty("models");
            var left = values[Base.SelectedIndex];
            var right = values[Candidate.SelectedIndex];
            var groups = Groups(left, right, classify, single);
            var delta = string.Join(" · ", groups.Skip(groups.Count > 1 ? 1 : 0));
            string truth = left.TryGetProperty("reason", out var reason) ? reason.ToString() : Text(left, "truth");
            current.Add(new(index, Text(row, "image"), truth, Describe(left), Describe(right), delta, groups));
            ++index;
        }
        var filters = new List<Filter> { new("전체", current.Count) };
        void Add(string name) => filters.Add(new(name, current.Count(r => r.Groups.Contains(name))));
        Add("오류 전체");
        if (!single)
        {
            Add(classify ? "새 오답" : "새 미검");
            Add("회복");
            Add(classify ? "계속 오답" : "계속 미검");
            if (!classify)
            {
                Add("새 과검");
                Add("기존 과검 증가");
                Add("과검 감소");
                Add("과검 수 동일");
            }
        }
        Add(single ? "정답" : "둘 다 정답");
        Add("평가 제외");
        CountNote.Text = single ? "같은 실행을 선택했습니다. 다른 모델을 선택하면 A → B 변화를 비교합니다."
            : $"공통 평가 {current.Count - filters[^1].Count:N0}장 · 장수 기준, 한 장이 여러 변화에 포함될 수 있습니다." +
              (classify ? "" : " 새 과검은 0건 → 1건 이상입니다. 과검은 위치를 비교하지 않습니다.");
        CaseFilters.ItemsSource = filters;
        CaseFilters.SelectedIndex = 0;
    }

    private void FilterChanged(object sender, RoutedEventArgs e)
    {
        if (CaseFilters.SelectedItem is not Filter filter) return;
        int? previous = (Images.SelectedItem as Row)?.Index;
        var data = current.Where(r => filter.Name == "전체" || r.Groups.Contains(filter.Name)).ToArray();
        Images.ItemsSource = data;
        Images.SelectedItem = data.FirstOrDefault(r => r.Index == previous) ?? data.FirstOrDefault();
        if (Images.SelectedItem is Row row) Images.ScrollIntoView(row);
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
        TargetNote.Text = ImageNote.Text = "";
        if (Images.SelectedItem is Row selected)
        {
            var sample = report.GetProperty("rows")[selected.Index];
            string hash = Short(Text(sample, "sha256"));
            if (TargetImage.Source is null)
                TargetNote.Text = Text(report, "task") is "classify" or "anomaly" || selected.Groups.Contains("평가 제외")
                    ? selected.Truth : $"{selected.Truth} · 정답 미리보기 없음";
            ImageNote.Text = $"{selected.Image} · {selected.Change}" + (hash.Length > 0 ? $" · {hash}" : "") +
                (OriginalImage.Source is null ? " · 원본 미리보기 없음" : "") +
                (BaseImage.Source is null ? " · A 미리보기 없음" : "") +
                (CandidateImage.Source is null ? " · B 미리보기 없음" : "");
        }
    }
}
