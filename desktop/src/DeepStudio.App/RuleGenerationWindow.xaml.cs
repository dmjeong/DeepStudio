using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class RuleGenerationWindow : Window
{
    private const int PageSize = 48;
    private sealed record Rule(string Id, string Name);
    private sealed record RunInfo(string Id, string Title);
    private sealed class Candidate(JsonElement item, HashSet<string> selected) : INotifyPropertyChanged
    {
        public string Id { get; } = Text(item, "id");
        public string File { get; } = Path.GetFileName(Text(item, "source"));
        public string Seed { get; } = item.GetProperty("seed").ToString();
        public string Original { get; } = Text(item, "original");
        public string Image { get; } = Text(item, "image");
        public string Mask { get; } = Text(item, "mask");
        public string Detail { get; } = FormatDetail(item);

        public event PropertyChangedEventHandler? PropertyChanged;
        public bool Selected
        {
            get => selected.Contains(Id);
            set
            {
                if (value ? selected.Add(Id) : selected.Remove(Id))
                    PropertyChanged?.Invoke(this, new(nameof(Selected)));
            }
        }

        private static string FormatDetail(JsonElement row)
        {
            var fraction = row.GetProperty("changed_fraction").GetDouble();
            var time = row.TryGetProperty("generation_sec", out var value) ? value.GetDouble() : 0;
            return $"실제 변경 {fraction:P2} · 생성 {time:F3}초";
        }
    }

    private readonly Workspace workspace;
    private readonly HashSet<string> selected = new(StringComparer.Ordinal);
    private string digest = "";
    private int page, count;
    private bool working, loadingRuns;

    internal RuleGenerationWindow(Workspace workspace)
    {
        this.workspace = workspace;
        InitializeComponent();
        DataContext = workspace;
        Loaded += async (_, _) => await Work(async () => await Refresh());
        Closing += (_, args) => args.Cancel = working;
    }

    private static string Text(JsonElement row, string name) => row.GetProperty(name).GetString() ?? "";

    private Task<JsonElement> Call(string action, params (string Key, object? Value)[] values)
    {
        var request = values.ToDictionary(item => item.Key, item => item.Value);
        request["project_path"] = workspace.ProjectPath;
        request["action"] = action;
        return workspace.RequestAsync("rule_generation", request);
    }

    private async Task Work(Func<Task> action)
    {
        if (working)
            return;
        working = true;
        ContentGrid.IsEnabled = false;
        Notice.Text = "";
        try { await action(); }
        catch (Exception error) { Notice.Text = error.Message; }
        finally
        {
            working = false;
            ContentGrid.IsEnabled = true;
        }
    }

    private async Task Refresh(string? preferred = null)
    {
        var state = await Call("state");
        digest = Text(state, "project_digest");
        var settings = state.GetProperty("settings");
        SourceFolder.Text = Text(settings, "folder");
        OutputFolder.Text = Text(settings, "output");
        RoiFile.Text = Text(settings, "roi");
        TextureFile.Text = Text(settings, "texture");
        PerImage.Text = settings.GetProperty("per_image").ToString();
        var values = settings.GetProperty("params");
        Intensity.Text = values.GetProperty("intensity").ToString();
        SizeRatio.Text = values.GetProperty("size_ratio").ToString();
        Feather.Text = values.GetProperty("feather").ToString();
        Roughness.Text = values.GetProperty("roughness").ToString();
        Patterns.Text = values.GetProperty("count").ToString();
        var seed = values.GetProperty("seed");
        Seed.Text = seed.ValueKind == JsonValueKind.Null ? "-1" : seed.ToString();
        Mix.IsChecked = values.GetProperty("mix_types").GetBoolean();
        var rules = state.GetProperty("types").EnumerateArray().Select(row => new Rule(Text(row, "id"), Text(row, "name"))).ToArray();
        var checkedRules = values.GetProperty("types").EnumerateArray().Select(item => item.GetString()).ToHashSet();
        Types.ItemsSource = rules;
        foreach (var rule in rules.Where(rule => checkedRules.Contains(rule.Id)))
            Types.SelectedItems.Add(rule);
        var runs = state.GetProperty("jobs").EnumerateArray().Select(row =>
            new RunInfo(Text(row, "id"), $"{Text(row, "created_at").Replace("T", " ")} · {Text(row, "status")}")).ToArray();
        loadingRuns = true;
        try
        {
            Runs.ItemsSource = runs;
            Runs.SelectedItem = runs.FirstOrDefault(item => item.Id == preferred) ?? runs.FirstOrDefault();
        }
        finally { loadingRuns = false; }
        page = 0;
        selected.Clear();
        await GetPage();
    }

    private static int Count(TextBox field) => int.TryParse(field.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var value) &&
        value is >= 1 and <= 100 ? value : throw new InvalidDataException($"{field.ToolTip}는 1~100 사이 정수여야 합니다.");

    private static double Ratio(TextBox field, double minimum) =>
        double.TryParse(field.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var value) &&
        value >= minimum && value <= 1 ? value : throw new InvalidDataException($"{field.ToolTip}의 범위는 {minimum}~1입니다.");

    private Dictionary<string, object?> Settings()
    {
        if (!long.TryParse(Seed.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var seed) ||
            seed < -1 || seed > uint.MaxValue)
            throw new InvalidDataException("시드는 -1 또는 0~4294967295 사이의 정수여야 합니다.");
        return new()
        {
            ["folder"] = SourceFolder.Text.Trim(), ["output"] = OutputFolder.Text.Trim(),
            ["roi"] = RoiFile.Text.Trim(), ["texture"] = TextureFile.Text.Trim(), ["per_image"] = Count(PerImage),
            ["params"] = new
            {
                intensity = Ratio(Intensity, .01), size_ratio = Ratio(SizeRatio, .001), count = Count(Patterns),
                feather = Ratio(Feather, 0), roughness = Ratio(Roughness, 0), mix_types = Mix.IsChecked == true,
                seed = seed == -1 ? (long?)null : seed, types = Types.SelectedItems.Cast<Rule>().Select(rule => rule.Id).ToArray()
            }
        };
    }

    private async Task SaveSettings(Dictionary<string, object?> options)
    {
        var result = await Call("save", ("project_digest", digest), ("settings", options));
        digest = Text(result, "project_digest");
        workspace.AcceptDatasetRevision(result);
    }

    private async void Save(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        await SaveSettings(Settings());
        Notice.Text = "프로젝트에 증강 설정을 저장했습니다.";
    });

    private void Browse(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: string name } || FindName(name) is not TextBox field)
            return;
        if (name is nameof(SourceFolder) or nameof(OutputFolder))
        {
            var folder = new OpenFolderDialog();
            if (folder.ShowDialog(this) == true)
                field.Text = folder.FolderName;
        }
        else
        {
            var file = new OpenFileDialog { Filter = "이미지|*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff|모든 파일|*.*" };
            if (file.ShowDialog(this) == true)
                field.Text = file.FileName;
        }
    }

    private async void Generate(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        var options = Settings();
        await SaveSettings(options);
        options["kind"] = "defects";
        options["project_path"] = workspace.ProjectPath;
        options["preview"] = sender is Button { Tag: "preview" };
        Notice.Text = "규칙 기반 생성 중";
        try
        {
            var result = await workspace.RunWorkspaceJobAsync(options, Notice.Text);
            await Refresh(result.Id);
            Notice.Text = $"검수 가능 {count}장";
        }
        catch (StudioJobCancelledException stopped)
        {
            await Refresh(stopped.JobId);
            Notice.Text = $"생성 중지 · 검수 가능 {count}장";
        }
    });

    private async void SelectRun(object sender, SelectionChangedEventArgs e)
    {
        if (loadingRuns || !IsLoaded)
            return;
        await Work(async () =>
        {
            page = 0;
            selected.Clear();
            await GetPage();
        });
    }

    private async void Page(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        Samples.CommitEdit(DataGridEditingUnit.Row, true);
        page = Math.Clamp(page + (sender is Button { Tag: "next" } ? 1 : -1), 0, Math.Max(0, (count - 1) / PageSize));
        await GetPage();
    });

    private async Task GetPage()
    {
        if (Runs.SelectedItem is not RunInfo run)
        {
            count = 0;
            Samples.ItemsSource = null;
            PageLabel.Text = "0 / 0";
            return;
        }
        var result = await Call("candidates", ("job_id", run.Id), ("offset", page * PageSize));
        count = result.GetProperty("count").GetInt32();
        PageLabel.Text = $"{page + 1} / {Math.Max(1, (count + PageSize - 1) / PageSize)} · {selected.Count}장 선택";
        Samples.ItemsSource = result.GetProperty("items").EnumerateArray().Select(row => new Candidate(row, selected)).ToArray();
        Samples.SelectedIndex = Samples.Items.Count == 0 ? -1 : 0;
    }

    private void SelectSample(object sender, SelectionChangedEventArgs e)
    {
        OriginalImage.Source = GeneratedImage.Source = ChangedMask.Source = null;
        SampleInfo.Text = "";
        if (Samples.SelectedItem is not Candidate sample)
            return;
        try
        {
            OriginalImage.Source = GenerationMaskWindow.ReadImage(sample.Original);
            GeneratedImage.Source = GenerationMaskWindow.ReadImage(sample.Image);
            ChangedMask.Source = GenerationMaskWindow.ReadImage(sample.Mask);
            SampleInfo.Text = sample.Detail;
        }
        catch (Exception error) { Notice.Text = error.Message; }
    }

    private void SelectVisible(object sender, RoutedEventArgs e)
    {
        Samples.CommitEdit(DataGridEditingUnit.Row, true);
        foreach (Candidate sample in Samples.Items)
            sample.Selected = true;
        Notice.Text = $"{selected.Count}장을 선택했습니다.";
    }

    private async void Publish(object sender, RoutedEventArgs e) => await Work(async () =>
    {
        Samples.CommitEdit(DataGridEditingUnit.Cell, true);
        Samples.CommitEdit(DataGridEditingUnit.Row, true);
        if (Runs.SelectedItem is not RunInfo run || selected.Count == 0)
            throw new InvalidOperationException("저장할 후보를 선택하세요.");
        var result = await workspace.RunWorkspaceJobAsync(new
        {
            kind = "defect_publish", project_path = workspace.ProjectPath, source_job = run.Id,
            sample_ids = selected.Order().ToArray(), output = OutputFolder.Text.Trim()
        }, "선택 후보 저장 중");
        Notice.Text = $"저장 {result.Output.GetProperty("saved").GetInt32()}장 · {Text(result.Output, "output_dir")}";
    });

    private async void CancelJob(object sender, RoutedEventArgs e)
    {
        try { await workspace.CancelAsync(); }
        catch (Exception error) { Notice.Text = error.Message; }
    }
}
