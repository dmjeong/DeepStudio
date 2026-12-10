using System.Globalization;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class JobStorageWindow : Window
{
    private sealed record Job(string Id, string Kind, string State, DateTimeOffset? Started, double Megabytes, string Project)
    {
        public bool Busy => State is "running" or "cancelling";
    }

    private readonly Workspace workspace;
    private readonly string project;
    private bool busy;
    internal string InferenceId { get; private set; } = "";
    internal HashSet<string> DeletedJobs { get; } = [];

    internal JobStorageWindow(Workspace workspace, string project)
    {
        this.workspace = workspace;
        this.project = project;
        InitializeComponent();
        UpdateButtons();
        Loaded += async (_, _) => await LoadAsync();
    }

    private async void Refresh(object sender, RoutedEventArgs e) => await LoadAsync();

    private async Task LoadAsync()
    {
        if (busy)
            return;
        SetBusy(true);
        try
        {
            var response = await workspace.RequestAsync("job_storage");
            var jobs = response.GetProperty("jobs").EnumerateArray().Select(row =>
            {
                DateTimeOffset? date = DateTimeOffset.TryParse(Text(row, "created_at"), CultureInfo.InvariantCulture,
                    DateTimeStyles.None, out var started) ? started.ToLocalTime() : null;
                return new Job(Text(row, "id"), Text(row, "kind"), Text(row, "status"), date,
                    row.GetProperty("bytes").GetDouble() / 1048576, Text(row, "project_path"));
            }).Where(row => project.Length == 0 || string.Equals(row.Project, project, StringComparison.OrdinalIgnoreCase))
              .OrderByDescending(row => row.Started).ToArray();
            Rows.ItemsSource = jobs;
            Status.Text = $"표시 {jobs.Length:N0}건 · {jobs.Sum(job => job.Megabytes):N1} MB  |  전체 {response.GetProperty("bytes").GetDouble() / 1048576:N1} MB";
        }
        catch (Exception error) { Status.Text = error.Message; }
        finally { SetBusy(false); }
    }

    private void OpenResult(object sender, RoutedEventArgs e)
    {
        if (Rows.SelectedItem is Job { Kind: "infer", State: "completed" } job)
        {
            InferenceId = job.Id;
            Close();
        }
    }

    private async void Backup(object sender, RoutedEventArgs e)
    {
        if (busy || Rows.SelectedItems.Count != 1 || Rows.SelectedItem is not Job { Busy: false } job)
            return;
        var picker = new SaveFileDialog { FileName = $"studio-{job.Id}.zip", DefaultExt = ".zip", Filter = "작업 ZIP|*.zip" };
        if (picker.ShowDialog(this) != true)
            return;
        SetBusy(true);
        try
        {
            await workspace.RequestAsync("job_archive", new { job_id = job.Id, path = picker.FileName });
            Status.Text = $"작업 ZIP을 저장했습니다. {picker.FileName}";
        }
        catch (Exception error) { Status.Text = error.Message; }
        finally { SetBusy(false); }
    }

    private async void Delete(object sender, RoutedEventArgs e)
    {
        var jobs = Rows.SelectedItems.Cast<Job>().ToArray();
        if (busy || jobs.Length == 0 || jobs.Any(job => job.Busy) ||
            MessageBox.Show(this, $"선택한 기록 {jobs.Length}건과 미리보기를 삭제합니다. 프로젝트와 보관한 추론 결과는 유지됩니다.",
                "작업 기록 삭제", MessageBoxButton.YesNo, MessageBoxImage.Question) != MessageBoxResult.Yes)
            return;
        SetBusy(true);
        try
        {
            var ids = jobs.Select(job => job.Id).ToArray();
            await workspace.RequestAsync("job_delete", new { job_ids = ids });
            DeletedJobs.UnionWith(ids);
        }
        catch (Exception error)
        {
            Status.Text = error.Message;
            return;
        }
        finally { SetBusy(false); }
        await LoadAsync();
    }

    private void SelectExpired(object sender, RoutedEventArgs e)
    {
        if (!int.TryParse(Days.Text, out var days) || days is < 1 or > 3650)
        {
            Status.Text = "보관 일수는 1~3650 사이로 입력하세요.";
            return;
        }
        var cutoff = DateTimeOffset.Now.AddDays(-days);
        Rows.UnselectAll();
        foreach (var job in Rows.Items.OfType<Job>().Where(job => !job.Busy && job.Started is DateTimeOffset date && date < cutoff))
            Rows.SelectedItems.Add(job);
    }

    private void SetBusy(bool value) { busy = value; UpdateButtons(); }
    private void UpdateButtons(object sender, SelectionChangedEventArgs e) => UpdateButtons();

    private void UpdateButtons()
    {
        if (Rows is null || OpenButton is null)
            return;
        var selected = Rows.SelectedItems;
        OpenButton.IsEnabled = !busy && selected.Count == 1 && Rows.SelectedItem is Job
            { Kind: "infer", State: "completed" } item && project.Length > 0 && item.Project.Length > 0;
        BackupButton.IsEnabled = !busy && selected.Count == 1 && Rows.SelectedItem is Job { Busy: false };
        DeleteButton.IsEnabled = !busy && selected.Count > 0 && selected.Cast<Job>().All(job => !job.Busy);
    }

    private static string Text(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";
}
