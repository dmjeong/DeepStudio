using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media.Imaging;

namespace DeepStudio.App;

public partial class GenerationPage : UserControl
{
    private sealed record Method(string Id, string Name);
    private sealed record Batch(string Id, string Name);
    private sealed record Rule(int Id, string Name, Method[] Methods)
    {
        public bool Selected { get; set; }
        public string Method { get; set; } = "scratch";
        public int Count { get; set; } = 2;
    }
    private sealed record Sample(string Id, string Name, string Original, string Preview, string Mask)
    {
        public bool Approved { get; set; }
    }

    private Workspace? workspace;
    private string currentProject = "";
    private string projectDigest = "";
    private int projectRevision, batchRevision;
    private bool loading;
    public GenerationPage() => InitializeComponent();
    internal void Attach(Workspace value) => workspace = value;

    private bool Current => workspace is not null && currentProject.Length != 0 &&
        workspace.ProjectPath == currentProject && workspace.DatasetDigest == projectDigest;

    private void ClearSamples()
    {
        ++batchRevision;
        Samples.ItemsSource = null;
        Original.Source = Preview.Source = Mask.Source = null;
    }

    internal void ResetProject()
    {
        ++projectRevision;
        currentProject = projectDigest = "";
        loading = false;
        Rules.CancelEdit(DataGridEditingUnit.Cell);
        Rules.CancelEdit(DataGridEditingUnit.Row);
        Rules.ItemsSource = SourceClass.ItemsSource = Batches.ItemsSource = null;
        ClearSamples();
        Note.Text = "";
    }

    internal async Task ActivateAsync()
    {
        if (workspace is null || Current) return;
        ResetProject();
        currentProject = workspace.ProjectPath;
        projectDigest = workspace.DatasetDigest;
        SourcePicker.Visibility = workspace.DatasetTask == "classify" ? Visibility.Visible : Visibility.Collapsed;
        if (currentProject.Length == 0) Note.Text = "프로젝트를 먼저 여세요.";
        else await RefreshAsync();
    }

    private async Task<bool> RefreshAsync(string? select = null)
    {
        if (workspace is null || !Current) return false;
        int revision = ++projectRevision;
        ClearSamples();
        try
        {
            var settings = await workspace.RequestAsync("generation_info",
                new { project_path = currentProject, project_digest = projectDigest });
            if (!Current || revision != projectRevision) return false;
            if (Rules.ItemsSource is null)
            {
                var methods = settings.GetProperty("methods").EnumerateArray()
                    .Select(row => new Method(S(row, "id"), S(row, "label"))).ToArray();
                Rules.ItemsSource = settings.GetProperty("classes").EnumerateArray()
                    .Select(row => new Rule(row[0].GetInt32(), row[1].GetString() ?? "", methods)).ToArray();
                SourceClass.ItemsSource = new[] { "" }.Concat(settings.GetProperty("source_classes")
                    .EnumerateArray().Select(row => row.GetString() ?? "")).ToArray();
                SourceClass.SelectedIndex = 0;
            }
            var batches = settings.GetProperty("batches").EnumerateArray()
                .Select(row => new Batch(S(row, "id"), $"{S(row, "created")} · {row.GetProperty("count").GetInt32()}장")).ToArray();
            loading = true;
            Batches.ItemsSource = batches;
            Batches.SelectedItem = batches.FirstOrDefault(b => b.Id == select) ?? batches.FirstOrDefault();
        }
        catch (Exception error)
        {
            if (revision == projectRevision) { ResetProject(); Note.Text = error.Message; }
            return false;
        }
        finally { if (revision == projectRevision) loading = false; }
        if (Batches.SelectedItem is Batch batch) return await SelectBatchAsync(batch);
        return select is null;
    }

    private async void Generate(object sender, RoutedEventArgs e) => await GenerateAsync();

    private async Task GenerateAsync()
    {
        if (workspace is null || !Current || Rules.ItemsSource is not Rule[] rules)
        {
            Note.Text = "프로젝트와 생성할 클래스를 먼저 확인하세요.";
            return;
        }
        try
        {
            if (!Rules.CommitEdit(DataGridEditingUnit.Cell, true) || !Rules.CommitEdit(DataGridEditingUnit.Row, true))
                throw new ArgumentException("생성 수량을 1~100 사이의 정수로 입력하세요.");
            var selected = rules.Where(row => row.Selected).Select(row => new { class_id = row.Id, method = row.Method, count = row.Count }).ToArray();
            if (selected.Length == 0) throw new ArgumentException("생성할 클래스에 체크하세요.");
            int revision = projectRevision;
            var result = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "project_generation", operation = "generate", project_path = currentProject, project_digest = projectDigest,
                rules = selected, source_class = SourceClass.SelectedItem as string ?? "", seed = int.Parse(Seed.Text, CultureInfo.InvariantCulture),
                size_min = Percent(SizeMin), size_max = Percent(SizeMax), strength_min = Percent(StrengthMin), strength_max = Percent(StrengthMax),
            }, "가상 불량 후보 생성 중");
            if (revision != projectRevision || !await RefreshAsync(S(result.Output, "batch_id"))) return;
            Note.Text = $"{result.Output.GetProperty("generated").GetInt32()}장 생성했습니다. 보관할 후보에 체크하세요.";
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private async void LoadBatch(object sender, SelectionChangedEventArgs e)
    {
        if (loading) return;
        if (Batches.SelectedItem is Batch batch) await SelectBatchAsync(batch);
        else ClearSamples();
    }

    private async Task<bool> SelectBatchAsync(Batch batch)
    {
        ClearSamples();
        if (workspace is null || !Current) return false;
        int revision = batchRevision;
        Note.Text = "";
        try
        {
            var result = await workspace.RequestAsync("generation_info",
                new { project_path = currentProject, project_digest = projectDigest, batch_id = batch.Id });
            if (!Current || revision != batchRevision || !ReferenceEquals(Batches.SelectedItem, batch)) return false;
            Samples.ItemsSource = result.GetProperty("samples").EnumerateArray()
                .Select((row, index) => new Sample(S(row, "id"), $"{index + 1} · {S(row, "class_name")}",
                    S(row, "original_path"), S(row, "preview_path"), S(row, "mask_path"))).ToArray();
            Samples.SelectedIndex = 0;
            return Samples.Items.Count > 0;
        }
        catch (Exception error)
        {
            if (revision == batchRevision) Note.Text = error.Message;
            return false;
        }
    }

    private void SelectSample(object sender, RoutedEventArgs e)
    {
        if (sender is CheckBox { DataContext: Sample row }) Samples.SelectedItem = row;
    }

    private void ShowSample(object sender, SelectionChangedEventArgs e)
    {
        Original.Source = Preview.Source = Mask.Source = null;
        if (Samples.SelectedItem is not Sample sample) return;
        try
        {
            Original.Source = ImageAt(sample.Original);
            Preview.Source = ImageAt(sample.Preview);
            Mask.Source = ImageAt(sample.Mask);
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private async void Publish(object sender, RoutedEventArgs e)
    {
        if (workspace is null || !Current || Batches.SelectedItem is not Batch batch || Samples.ItemsSource is not Sample[] samples)
        {
            Note.Text = "먼저 불량을 생성하거나 생성 기록을 선택하세요.";
            return;
        }
        try
        {
            var approved = samples.Where(row => row.Approved).Select(row => row.Id).ToArray();
            if (approved.Length == 0) throw new ArgumentException("검수 후 저장할 후보에 체크하세요.");
            int revision = projectRevision;
            var result = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "project_generation", operation = "publish", project_path = currentProject, project_digest = projectDigest,
                batch_id = batch.Id, sample_ids = approved,
            }, "승인한 이미지·정답 저장 중");
            if (!Current || revision != projectRevision) return;
            Note.Text = $"생성 프로젝트 · {S(result.Output, "project_path")}";
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private void OpenReference(object sender, RoutedEventArgs e)
    {
        if (workspace?.DatasetTask != "segment")
        {
            Note.Text = "정답 참조 합성은 Segmentation 프로젝트에서 사용할 수 있습니다.";
            return;
        }
        new SegSynthesisWindow(workspace) { Owner = Window.GetWindow(this) }.ShowDialog();
    }

    private void OpenRuleGeneration(object sender, RoutedEventArgs e)
    {
        if (workspace is null || workspace.ProjectPath.Length == 0)
        {
            Note.Text = "먼저 프로젝트를 여세요.";
            return;
        }
        new RuleGenerationWindow(workspace) { Owner = Window.GetWindow(this) }.ShowDialog();
    }

    private void OpenDiffusion(object sender, RoutedEventArgs e)
    {
        if (workspace is null || workspace.ProjectPath.Length == 0)
        {
            Note.Text = "먼저 프로젝트를 여세요.";
            return;
        }
        new DiffusionGenerationWindow(workspace) { Owner = Window.GetWindow(this) }.ShowDialog();
    }

    private void OpenLearned(object sender, RoutedEventArgs e)
    {
        if (workspace is null || workspace.ProjectPath.Length == 0)
        {
            Note.Text = "먼저 프로젝트를 여세요.";
            return;
        }
        new LearnedGenerationWindow(workspace) { Owner = Window.GetWindow(this) }.ShowDialog();
    }

    private async void Cancel(object sender, RoutedEventArgs e) { if (workspace is not null) await workspace.CancelAsync(); }

    private static BitmapImage ImageAt(string path)
    {
        using var stream = File.OpenRead(path);
        var image = new BitmapImage();
        image.BeginInit(); image.CacheOption = BitmapCacheOption.OnLoad; image.StreamSource = stream; image.EndInit(); image.Freeze();
        return image;
    }

    private static double Percent(TextBox field) => double.Parse(field.Text, CultureInfo.InvariantCulture) / 100.0;
    private static string S(JsonElement row, string key) => row.GetProperty(key).GetString() ?? "";
}
