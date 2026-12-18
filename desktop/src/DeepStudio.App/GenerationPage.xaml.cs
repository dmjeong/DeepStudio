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
    private int batchRevision;
    private bool loading;
    public GenerationPage() => InitializeComponent();
    internal void Attach(Workspace value) => workspace = value;

    internal async Task ActivateAsync()
    {
        if (workspace is null || currentProject == workspace.ProjectPath)
            return;
        currentProject = workspace.ProjectPath;
        SourcePicker.Visibility = workspace.DatasetTask == "classify" ? Visibility.Visible : Visibility.Collapsed;
        Rules.ItemsSource = Batches.ItemsSource = Samples.ItemsSource = null;
        Original.Source = Preview.Source = Mask.Source = null;
        Note.Text = currentProject.Length == 0 ? "프로젝트를 먼저 여세요." : "";
        if (currentProject.Length > 0)
            await RefreshAsync(currentProject);
    }

    private async Task RefreshAsync(string path, string? select = null)
    {
        if (workspace is null)
            return;
        try
        {
            var settings = await workspace.RequestAsync("generation_info", new { project_path = path });
            if (currentProject != path) return;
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
            loading = true;
            var batches = settings.GetProperty("batches").EnumerateArray()
                .Select(row => new Batch(S(row, "id"), $"{S(row, "created")} · {row.GetProperty("count").GetInt32()}장")).ToArray();
            Batches.ItemsSource = batches;
            Batches.SelectedItem = batches.FirstOrDefault(b => b.Id == select) ?? batches.FirstOrDefault();
        }
        catch (Exception error) { Note.Text = error.Message; }
        finally { loading = false; }
        if (Batches.SelectedItem is Batch batch)
            await SelectBatchAsync(batch);
    }

    private async void Generate(object sender, RoutedEventArgs e) => await GenerateAsync();

    private async Task GenerateAsync()
    {
        if (workspace is null || currentProject.Length == 0 || Rules.ItemsSource is not Rule[] rules)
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
            var result = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "project_generation", operation = "generate", project_path = currentProject,
                rules = selected, source_class = SourceClass.SelectedItem as string ?? "", seed = int.Parse(Seed.Text, CultureInfo.InvariantCulture),
                size_min = Percent(SizeMin), size_max = Percent(SizeMax), strength_min = Percent(StrengthMin), strength_max = Percent(StrengthMax),
            }, "가상 불량 후보 생성 중");
            await RefreshAsync(currentProject, S(result.Output, "batch_id"));
            Note.Text = $"{result.Output.GetProperty("generated").GetInt32()}장 생성했습니다. 보관할 후보에 체크하세요.";
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private async void LoadBatch(object sender, SelectionChangedEventArgs e)
    {
        if (!loading && Batches.SelectedItem is Batch batch) await SelectBatchAsync(batch);
    }

    private async Task SelectBatchAsync(Batch batch)
    {
        if (workspace is null) return;
        int revision = ++batchRevision;
        string path = currentProject;
        try
        {
            var result = await workspace.RequestAsync("generation_info", new { project_path = path, batch_id = batch.Id });
            if (path != currentProject || revision != batchRevision) return;
            Samples.ItemsSource = result.GetProperty("samples").EnumerateArray()
                .Select((row, index) => new Sample(S(row, "id"), $"{index + 1} · {S(row, "class_name")}",
                    S(row, "original_path"), S(row, "preview_path"), S(row, "mask_path"))).ToArray();
            Samples.SelectedIndex = 0;
        }
        catch (Exception error) { Note.Text = error.Message; }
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
        if (workspace is null || Batches.SelectedItem is not Batch batch || Samples.ItemsSource is not Sample[] samples)
        {
            Note.Text = "먼저 불량을 생성하거나 생성 기록을 선택하세요.";
            return;
        }
        try
        {
            var approved = samples.Where(row => row.Approved).Select(row => row.Id).ToArray();
            if (approved.Length == 0) throw new ArgumentException("검수 후 저장할 후보에 체크하세요.");
            var result = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "project_generation", operation = "publish", project_path = currentProject,
                batch_id = batch.Id, sample_ids = approved,
            }, "승인한 이미지·정답 저장 중");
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
