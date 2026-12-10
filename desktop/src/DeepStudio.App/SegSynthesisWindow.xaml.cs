using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class SegSynthesisWindow : Window
{
    private sealed record PolicyChoice(string Id, string Name);
    private sealed record Definition(int Id, string Name, string DefaultPolicy);
    private sealed record CatalogEntry(string Id, string Caption);
    private sealed record SampleEntry(string Id, string Caption, string Status, int Revision);
    private sealed class ClassEntry(Definition definition, PolicyChoice[] choices, string policy, int train, int val,
        bool selected, int count)
    {
        public int Id { get; } = definition.Id;
        public string Name { get; } = definition.Name;
        public int Train { get; } = train;
        public int Val { get; } = val;
        public PolicyChoice[] Choices { get; } = choices;
        public string Policy { get; set; } = policy;
        public bool Selected { get; set; } = selected;
        public int Count { get; set; } = count;
    }

    private readonly Workspace workspace;
    private Definition[] definitions = [];
    private PolicyChoice[] policies = [];
    private bool running;
    private bool setting;
    private int profileLoad;
    private int batchLoad;
    private int sampleLoad;
    private JsonElement profile;
    private JsonElement batch;
    private JsonElement current;
    private string resultPath = "";
    private string publishedProject = "";

    internal SegSynthesisWindow(Workspace workspace)
    {
        this.workspace = workspace;
        InitializeComponent();
        Loaded += async (_, _) => await WithErrors(() => RefreshAsync());
    }

    private async Task RefreshAsync(string? selectedProfile = null, string? selectedBatch = null)
    {
        selectedProfile ??= (Profiles.SelectedItem as CatalogEntry)?.Id;
        selectedBatch ??= (Batches.SelectedItem as CatalogEntry)?.Id;
        var data = await Call("state");
        definitions = data.GetProperty("classes").EnumerateArray().Select(row => new Definition(
            row.GetProperty("id").GetInt32(), Field(row, "name"), Field(row, "default_policy"))).ToArray();
        policies = data.GetProperty("policies").EnumerateObject().Select(row => new PolicyChoice(
            row.Name, row.Value.GetString() ?? row.Name)).ToArray();
        setting = true;
        try
        {
            SetCatalog(Profiles, data.GetProperty("profiles"), selectedProfile,
                row => $"{Time(row)} · 참조 {row.GetProperty("donors")}개");
            SetCatalog(Batches, data.GetProperty("batches"), selectedBatch,
                row => $"{Time(row)} · {Field(row, "split")} · {row.GetProperty("samples")}장");
        }
        finally { setting = false; }
        await LoadProfileAsync();
        await LoadBatchAsync();
        if (Field(data, "diagnostic") is { Length: > 0 } detail)
            Diagnostic.Text = detail;
    }

    private static string Time(JsonElement row) => DateTimeOffset.TryParse(Field(row, "created"),
        CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var time) ? time.ToLocalTime().ToString("MM-dd HH:mm") : "";

    private static void SetCatalog(ComboBox control, JsonElement rows, string? selected, Func<JsonElement, string> caption)
    {
        var entries = rows.EnumerateArray().Select(row => new CatalogEntry(Field(row, "id"), caption(row))).ToArray();
        control.ItemsSource = entries;
        control.SelectedItem = entries.FirstOrDefault(item => item.Id == selected) ?? entries.FirstOrDefault();
    }

    private async void SelectProfile(object sender, SelectionChangedEventArgs e)
    {
        if (!setting && !running)
            await WithErrors(LoadProfileAsync);
    }

    private void SelectSplit(object sender, SelectionChangedEventArgs e)
    {
        if (!setting && ClassRows is not null)
            DisplayClasses(preserveEdits: true, resetSelection: true);
    }

    private async Task LoadProfileAsync()
    {
        int request = ++profileLoad;
        JsonElement result = Profiles.SelectedItem is CatalogEntry entry
            ? await Call("profile", ("profile_id", entry.Id)) : default;
        if (request != profileLoad)
            return;
        profile = result;
        if (profile.ValueKind == JsonValueKind.Object)
        {
            IncludeUnlabelled.IsChecked = profile.GetProperty("include_unlabelled").GetBoolean();
            Diagnostic.Text = Field(profile, "diagnostic");
        }
        DisplayClasses(preserveEdits: false, resetSelection: true);
    }

    private void DisplayClasses(bool preserveEdits, bool resetSelection)
    {
        var previous = (ClassRows.ItemsSource as ClassEntry[] ?? []).ToDictionary(row => row.Id);
        ClassRows.ItemsSource = definitions.Select(row =>
        {
            previous.TryGetValue(row.Id, out var old);
            var train = Count(row.Id, "train");
            var val = Count(row.Id, "val");
            string policy = profile.ValueKind == JsonValueKind.Object
                ? Field(profile.GetProperty("policies"), row.Id.ToString(CultureInfo.InvariantCulture))
                : row.DefaultPolicy;
            return new ClassEntry(row, policies, preserveEdits && old is not null ? old.Policy : policy, train, val,
                   resetSelection ? (SplitValue == "train" ? train : val) > 0 : old?.Selected == true, old?.Count ?? 5);
        }).ToArray();
    }

    private int Count(int id, string split) => profile.ValueKind == JsonValueKind.Object
        && profile.GetProperty("counts").TryGetProperty(split, out var counts)
        && counts.TryGetProperty(id.ToString(CultureInfo.InvariantCulture), out var amount) ? amount.GetInt32() : 0;

    private string SplitValue => Choice(Split) ?? "train";
    private static string? Choice(ComboBox box) => (box.SelectedItem as ComboBoxItem)?.Tag as string;

    private Dictionary<string, string> CurrentPolicies()
    {
        ClassRows.CommitEdit(DataGridEditingUnit.Cell, true);
        ClassRows.CommitEdit(DataGridEditingUnit.Row, true);
        return (ClassRows.ItemsSource as ClassEntry[] ?? []).ToDictionary(row =>
            row.Id.ToString(CultureInfo.InvariantCulture), row => row.Policy);
    }

    private async void Analyze(object sender, RoutedEventArgs e) => await Run("analyze", new
    {
        kind = "seg_synthesis", operation = "analyze", project_path = workspace.ProjectPath,
        include_unlabelled = IncludeUnlabelled.IsChecked == true, policies = CurrentPolicies(),
    });

    private async void Generate(object sender, RoutedEventArgs e)
    {
        await WithErrors(async () =>
        {
            if (Profiles.SelectedItem is not CatalogEntry selected || Field(profile, "id") != selected.Id)
                throw new InvalidOperationException("먼저 프로젝트 정답을 분석하세요.");
            var currentPolicies = CurrentPolicies();
            if (currentPolicies.Any(item => item.Value != Field(profile.GetProperty("policies"), item.Key))
                || profile.GetProperty("include_unlabelled").GetBoolean() != (IncludeUnlabelled.IsChecked == true))
                throw new InvalidOperationException("분석 설정이 바뀌었습니다. 정답 분석을 다시 실행하세요.");
            bool preview = sender is Button { Tag: "preview" };
            var counts = (ClassRows.ItemsSource as ClassEntry[] ?? [])
                .Where(row => row.Selected && (SplitValue == "train" ? row.Train : row.Val) > 0)
                .ToDictionary(row => row.Id.ToString(CultureInfo.InvariantCulture), row => preview ? 1 : row.Count);
            if (counts.Count == 0)
                throw new InvalidOperationException("참조가 있는 클래스를 하나 이상 선택하세요.");
            if (!int.TryParse(Seed.Text, NumberStyles.None, CultureInfo.InvariantCulture, out int seed))
                throw new InvalidOperationException("시드는 0 이상의 정수입니다.");
            string mode = Choice(Mode) ?? "new_shape";
            if (Allowed.Text.Trim() is { Length: > 0 } path && (!Path.IsPathFullyQualified(path) || !File.Exists(path)))
                throw new InvalidOperationException("허용 영역 PNG 파일을 확인하세요.");
            await Run("generate", new
            {
                kind = "seg_synthesis", operation = "generate", project_path = workspace.ProjectPath,
                profile_id = selected.Id, counts, split = SplitValue, seed, allowed_path = Allowed.Text.Trim(),
                tolerance = Number(Tolerance),
                variation = new { mode, size_min = mode == "reference" ? 1 : Number(SizeMin) / 100,
                    size_max = mode == "reference" ? 1 : Number(SizeMax) / 100,
                    strength_min = Number(StrengthMin) / 100, strength_max = Number(StrengthMax) / 100,
                    shape_amount = mode == "reference" ? 0 : Number(Shape) / 100 },
            });
        });
    }

    private static double Number(TextBox input) =>
        double.TryParse(input.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value) && double.IsFinite(value)
        ? value : throw new InvalidOperationException("생성 설정의 숫자를 확인하세요.");

    private void PickAllowed(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Filter = "허용 영역 PNG|*.png" };
        if (picker.ShowDialog(this) == true)
            Allowed.Text = picker.FileName;
    }

    private async void SelectBatch(object sender, SelectionChangedEventArgs e)
    {
        if (!setting && !running)
            await WithErrors(LoadBatchAsync);
    }

    private async Task LoadBatchAsync()
    {
        int request = ++batchLoad;
        ++sampleLoad;
        current = default;
        JsonElement result = Batches.SelectedItem is CatalogEntry entry
            ? await Call("batch", ("batch_id", entry.Id)) : default;
        if (request != batchLoad)
            return;
        string? previous = (Samples.SelectedItem as SampleEntry)?.Id;
        batch = result;
        var rows = result.ValueKind != JsonValueKind.Object ? [] : batch.GetProperty("samples").EnumerateArray()
            .Select(row =>
            {
                string id = Field(row, "id");
                string status = Field(row, "status");
                var name = batch.GetProperty("classes")[row.GetProperty("class_id").GetInt32()].GetString();
                return new SampleEntry(id, $"{name} · {State(status)} · {id}", status, row.GetProperty("revision").GetInt32());
            }).ToArray();
        setting = true;
        try
        {
            Samples.ItemsSource = rows;
            Samples.SelectedItem = rows.FirstOrDefault(row => previous == row.Id) ?? rows.FirstOrDefault();
        }
        finally { setting = false; }
        await LoadSampleAsync();
    }

    private async void SelectSample(object sender, SelectionChangedEventArgs e)
    {
        if (!setting && !running)
            await WithErrors(LoadSampleAsync);
    }

    private async Task LoadSampleAsync()
    {
        int request = ++sampleLoad;
        current = default;
        SampleInfo.Text = "";
        Original.Source = Generated.Source = Reference.Source = null;
        if (Batches.SelectedItem is not CatalogEntry selected || Samples.SelectedItem is not SampleEntry sample)
            return;
        var result = await Call("sample", ("batch_id", selected.Id), ("sample_id", sample.Id));
        if (request != sampleLoad)
            return;
        current = result;
        var paths = result.GetProperty("paths");
        Original.Source = GenerationMaskWindow.ReadImage(Field(paths, "original"));
        Generated.Source = GenerationMaskWindow.ReadImage(Field(paths, "image"));
        Reference.Source = GenerationMaskWindow.ReadImage(Field(paths, "reference"));
        SampleInfo.Text = $"{Field(result, "label")} · {State(Field(result, "status"))} · {result.GetProperty("width")}×{result.GetProperty("height")}";
    }

    private static string State(string value) => value switch { "approved" => "승인", "rejected" => "제외", _ => "미검수" };

    private async void Review(object sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string value })
            await WithErrors(() => ReviewAsync(value));
    }

    private async void EditMask(object sender, RoutedEventArgs e) => await WithErrors(async () =>
    {
        if (current.ValueKind != JsonValueKind.Object || running)
            throw new InvalidOperationException("생성 후보를 선택하세요.");
        var dialog = new GenerationMaskWindow(Field(current.GetProperty("paths"), "image"),
            current.GetProperty("width").GetInt32(), current.GetProperty("height").GetInt32(),
            Convert.FromBase64String(Field(current, "indices_b64")),
            current.GetProperty("classes").EnumerateArray().Select(item => item.GetString() ?? "").ToArray(),
            current.GetProperty("class_id").GetInt32()) { Owner = this };
        if (dialog.ShowDialog() == true)
            await ReviewAsync("pending", Convert.ToBase64String(dialog.Pixels.Span));
    });

    private async Task ReviewAsync(string state, string? pixels = null)
    {
        if (running || Batches.SelectedItem is not CatalogEntry batchEntry || Samples.SelectedItem is not SampleEntry sample
            || Field(batch, "id") != batchEntry.Id || Field(current, "id") != sample.Id)
            throw new InvalidOperationException("불러온 생성 후보를 선택하세요.");
        bool previous = setting;
        setting = true;
        try
        {
            await Call("review", ("batch_id", batchEntry.Id), ("sample_id", sample.Id),
                ("status", state), ("revision", sample.Revision), ("indices_b64", pixels));
            await LoadBatchAsync();
            Status.Text = "검수를 저장했습니다.";
        }
        finally { setting = previous; }
    }

    private async void SaveImages(object sender, RoutedEventArgs e) => await WithErrors(async () =>
    {
        if (Batches.SelectedItem is not CatalogEntry selected || Field(batch, "id") != selected.Id
            || Samples.ItemsSource is not SampleEntry[] entries)
            throw new InvalidOperationException("저장할 배치를 선택하세요.");
        var ids = Choice(SaveScope) switch
        {
            "approved" => entries.Where(row => row.Status == "approved").Select(row => row.Id).ToArray(),
            "remaining" => entries.Where(row => row.Status != "rejected").Select(row => row.Id).ToArray(),
            _ when Samples.SelectedItem is SampleEntry entry => [entry.Id],
            _ => Array.Empty<string>(),
        };
        if (ids.Length == 0)
            throw new InvalidOperationException("저장할 후보가 없습니다.");
        var picker = new OpenFolderDialog { Title = "새 이미지와 정답 마스크를 저장할 폴더" };
        if (picker.ShowDialog(this) == true)
            await Run("save_images", new { kind = "seg_synthesis", operation = "save_images",
                project_path = workspace.ProjectPath, batch_id = selected.Id, sample_ids = ids, output_dir = picker.FolderName });
    });

    private async void Publish(object sender, RoutedEventArgs e) => await WithErrors(async () =>
    {
        if (Batches.SelectedItem is not CatalogEntry selected || Field(batch, "split") != "train")
            throw new InvalidOperationException("Train 합성 배치를 선택하세요.");
        await Run("publish", new { kind = "seg_synthesis", operation = "publish",
            project_path = workspace.ProjectPath, batch_id = selected.Id });
    });

    private async Task Run(string operation, object options)
    {
        if (!workspace.CanEdit || running)
            return;
        await WithErrors(async () =>
        {
            running = true;
            Tabs.IsEnabled = false;
            try
            {
                var result = await workspace.RunWorkspaceJobAsync(options, "분할 합성 작업 중", item =>
                {
                    if (Field(item, "event") == "log_message" && item.GetProperty("args").GetArrayLength() > 0)
                        Status.Text = item.GetProperty("args")[0].ToString();
                });
                if (operation == "generate")
                {
                    await RefreshAsync(selectedBatch: Field(result.Output, "batch_id"));
                    Tabs.SelectedItem = ReviewTab;
                    Status.Text = $"생성 {result.Output.GetProperty("generated")}장 · 제외 {result.Output.GetProperty("failures").GetArrayLength()}장";
                    if (result.Output.GetProperty("failures").GetArrayLength() != 0)
                        Diagnostic.Text = string.Join(Environment.NewLine, result.Output.GetProperty("failures").EnumerateArray()
                            .Select(item => Field(item, "reason")).Take(30));
                }
                else if (operation == "analyze")
                {
                    await RefreshAsync(selectedProfile: Field(result.Output, "profile_id"));
                    Status.Text = "정답 분석을 완료했습니다.";
                }
                else if (operation == "save_images")
                {
                    resultPath = Field(result.Output, "export_dir");
                    Status.Text = resultPath;
                }
                else if (operation == "publish")
                {
                    publishedProject = Field(result.Output, "project_path");
                    resultPath = Path.GetDirectoryName(publishedProject) ?? "";
                    Status.Text = publishedProject;
                }
            }
            catch
            {
                if (operation == "analyze")
                {
                    var diagnostic = await Call("state");
                    Diagnostic.Text = Field(diagnostic, "diagnostic");
                }
                throw;
            }
            finally
            {
                running = false;
                Tabs.IsEnabled = true;
            }
        });
    }

    private Task<JsonElement> Call(string action, params (string Name, object? Value)[] values)
    {
        var request = values.ToDictionary(item => item.Name, item => item.Value);
        request["action"] = action;
        request["project_path"] = workspace.ProjectPath;
        return workspace.RequestAsync("synthesis_page", request);
    }

    private async Task WithErrors(Func<Task> action)
    {
        try { await action(); }
        catch (Exception error) { Status.Text = error.Message; }
    }

    private async void Cancel(object sender, RoutedEventArgs e)
    {
        if (running)
            await workspace.CancelAsync();
    }

    private void OpenOutput(object sender, RoutedEventArgs e)
    {
        if (!Directory.Exists(resultPath))
            return;
        try { Process.Start(new ProcessStartInfo(resultPath) { UseShellExecute = true }); }
        catch (Exception error) { Status.Text = error.Message; }
    }

    private async void OpenProject(object sender, RoutedEventArgs e)
    {
        if (running || !File.Exists(publishedProject))
            return;
        await workspace.OpenProjectAsync(publishedProject);
        Close();
    }

    private void CloseWindow(object sender, RoutedEventArgs e) => Close();

    protected override void OnClosing(CancelEventArgs e)
    {
        e.Cancel = running;
        if (running)
            Status.Text = "진행 중인 작업을 중단하거나 완료한 뒤 닫으세요.";
        base.OnClosing(e);
    }

    private static string Field(JsonElement row, string name) =>
        row.ValueKind == JsonValueKind.Object && row.TryGetProperty(name, out var value)
        && value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";
}
