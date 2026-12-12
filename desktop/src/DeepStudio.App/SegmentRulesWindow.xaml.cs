using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Windows;
using System.Windows.Controls;

namespace DeepStudio.App;

internal sealed record SegmentLimit([property: JsonPropertyName("min_area")] int Area,
    [property: JsonPropertyName("min_score")] double Score);
internal sealed record SegmentRules([property: JsonPropertyName("min_area")] int Area,
    [property: JsonPropertyName("min_score")] double Score,
    [property: JsonPropertyName("per_class")] Dictionary<string, SegmentLimit> Classes);

public partial class SegmentRulesWindow : Window
{
    private sealed class Entry(string name, SegmentLimit? limit)
    {
        public string Name { get; } = name;
        public string Area { get; set; } = limit?.Area.ToString(CultureInfo.InvariantCulture) ?? "";
        public string Score { get; set; } = limit?.Score.ToString(CultureInfo.InvariantCulture) ?? "";

        public SegmentLimit Read(SegmentLimit? fallback = null)
        {
            int area = fallback?.Area ?? 0;
            double score = fallback?.Score ?? -1;
            if ((!string.IsNullOrWhiteSpace(Area) && !int.TryParse(Area, CultureInfo.InvariantCulture, out area)) || area is < 1 or > 100_000_000)
                throw new ArgumentException($"{Name}의 면적은 1~100,000,000 사이 정수로 입력하세요.");
            if ((!string.IsNullOrWhiteSpace(Score) && !double.TryParse(Score, NumberStyles.Float,
                CultureInfo.InvariantCulture, out score)) || !double.IsFinite(score) || score is < 0 or > 1)
                throw new ArgumentException($"{Name}의 점수는 0에서 1 사이로 입력하세요.");
            return new(area, score);
        }
    }

    private readonly SegmentRules initial;
    private readonly string[] names;
    private readonly Func<SegmentRules, bool, Task<JsonElement>> suggest;
    private readonly string? rulesPath;
    internal SegmentRules Selected { get; private set; }

    internal SegmentRulesWindow(SegmentRules rules, string[] names, Func<SegmentRules, bool, Task<JsonElement>> suggest,
        string? checkpoint)
    {
        InitializeComponent();
        initial = Selected = rules;
        this.names = names;
        this.suggest = suggest;
        if (File.Exists(checkpoint) && Path.GetExtension(checkpoint).ToLowerInvariant() is ".pt" or ".pth")
            rulesPath = Path.ChangeExtension(checkpoint, ".rules.json");
        Save.Visibility = rulesPath is null ? Visibility.Collapsed : Visibility.Visible;
        Save.ToolTip = rulesPath;
        RestoreDefaults();
    }

    private void Display(SegmentRules rules, string[] classes)
    {
        var rows = new List<Entry> { new("기본값", new(rules.Area, rules.Score)) };
        foreach (string name in classes.Concat(rules.Classes.Keys).Distinct())
            rows.Add(new(name, rules.Classes.GetValueOrDefault(name)));
        Table.ItemsSource = rows;
    }

    private SegmentRules Read()
    {
        Table.CommitEdit(DataGridEditingUnit.Cell, true);
        Table.CommitEdit(DataGridEditingUnit.Row, true);
        var rows = (List<Entry>)Table.ItemsSource;
        var defaults = rows[0].Read();
        var limits = rows.Skip(1).Where(row => !string.IsNullOrWhiteSpace(row.Area) || !string.IsNullOrWhiteSpace(row.Score))
            .ToDictionary(row => row.Name, row => row.Read(defaults));
        return new(defaults.Area, defaults.Score, limits);
    }

    private void Reset(object sender, RoutedEventArgs e) => RestoreDefaults();

    private void RestoreDefaults()
    {
        Display(initial, names);
        Report.Text = "현재 추론 전체에서 후보를 찾습니다. 정답이 없는 이미지는 기본적으로 제외합니다. 별도 시험 이미지에서도 미검과 오검출을 확인하세요.";
    }

    internal SegmentRules VerifyClassEdit(string name)
    {
        var entry = ((List<Entry>)Table.ItemsSource).Single(row => row.Name == name);
        entry.Area = "6000";
        entry.Score = "0.35";
        return Read();
    }

    private async void Propose(object sender, RoutedEventArgs e)
    {
        try
        {
            var current = Read();
            Table.IsEnabled = Actions.IsEnabled = AssumeNormal.IsEnabled = Accept.IsEnabled = false;
            Report.Text = "전체 결과의 결함과 정답을 비교하고 있습니다.";
            var response = await suggest(current, AssumeNormal.IsChecked == true);
            if (!IsVisible) return;
            Display(response.GetProperty("rules").Deserialize<SegmentRules>()!,
                    response.GetProperty("class_names").Deserialize<string[]>()!);
            Report.Text = response.GetProperty("summary").GetString();
        }
        catch (Exception error) { Report.Text = error.Message; }
        finally { Table.IsEnabled = Actions.IsEnabled = AssumeNormal.IsEnabled = Accept.IsEnabled = true; }
    }

    private void Apply(object sender, RoutedEventArgs e)
    {
        try
        {
            Selected = Read();
            if (Save.IsChecked == true && rulesPath is not null)
            {
                bool replace = File.Exists(rulesPath);
                if (replace && MessageBox.Show(this, $"기존 기준을 덮어쓸까요?\n{rulesPath}", Title,
                    MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes)
                    return;
                string staging = rulesPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
                try
                {
                    File.WriteAllBytes(staging, JsonSerializer.SerializeToUtf8Bytes(new { schema_version = 1, rules = Selected }));
                    File.Move(staging, rulesPath, replace);
                }
                finally { File.Delete(staging); }
            }
            DialogResult = true;
        }
        catch (Exception error) { Report.Text = error.Message; }
    }
}
