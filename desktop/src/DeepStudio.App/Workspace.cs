using System.ComponentModel;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using DeepStudio.EngineClient;

namespace DeepStudio.App;

internal sealed record CatalogRow(string Id, string Task, string ReleaseStatus);

internal sealed partial class Workspace(EngineConnection connection) : INotifyPropertyChanged
{
    private bool connected;
    private bool busy;
    private string connectionStatus = "엔진 연결 중";
    private string status = "엔진을 준비하고 있습니다.";
    private string projectName = "프로젝트 미선택";
    private string projectPath = "";
    private IReadOnlyList<CatalogRow> models = [];

    public event PropertyChangedEventHandler? PropertyChanged;
    internal event Action? ProjectLoaded;

    public bool Connected => connected;
    public bool CanEdit => connected && !busy;
    public string ConnectionStatus { get => connectionStatus; private set => Set(ref connectionStatus, value); }
    public string Status { get => status; private set => Set(ref status, value); }
    public string ProjectName { get => projectName; private set => Set(ref projectName, value); }
    public string TaskLabel => TaskName(projectTask);
    public string ProjectPath { get => projectPath; private set => Set(ref projectPath, value); }
    public string VersionLabel { get; } = "WPF " + typeof(Workspace).Assembly
        .GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion;
    public IReadOnlyList<CatalogRow> Models { get => models; private set => Set(ref models, value); }

    internal async Task ConnectAsync()
    {
        try
        {
            var hello = await RequestAsync("hello", new { protocol_version = 1 });
            if (hello.GetProperty("protocol_version").GetInt32() != 1)
                throw new InvalidOperationException("Python 엔진의 통신 버전이 다릅니다.");
            var catalog = await RequestAsync("catalog");
            Models = catalog.GetProperty("models").EnumerateArray().Select(item => new CatalogRow(
                RequiredString(item, "model_id"),
                TaskName(RequiredString(item, "task")),
                RequiredString(item, "release_status"))).ToArray();
            connected = true;
            PropertyChanged?.Invoke(this, new(nameof(Connected)));
            NotifyWorkflowOptions();
            ConnectionStatus = "엔진 연결됨";
            Status = "프로젝트를 열 수 있습니다.";
        }
        catch (Exception error)
        {
            ConnectionStatus = "연결 오류";
            string detail = connection.Diagnostics.Trim();
            Status = detail.Length == 0 ? error.Message : error.Message + Environment.NewLine + detail;
        }
    }

    internal Task OpenProjectAsync(string path) => RunAsync(async () =>
    {
        var response = await RequestAsync("project_open", new { path });
        DisplayProject(response);
        Status = response.TryGetProperty("recovery_warnings", out var warnings) && warnings.GetArrayLength() != 0
            ? warnings[0].GetString() ?? "학습 이력 복구를 확인하세요."
            : "프로젝트를 열었습니다.";
    });

    internal Task SaveProjectAsync() => RunAsync(async () =>
    {
        if (ProjectPath.Length == 0)
            return;
        var result = await RequestAsync("project_save", new { project_path = ProjectPath, project_digest = projectDigest });
        AcceptDatasetRevision(result);
        Status = "프로젝트를 저장했습니다.";
    });

    private void DisplayProject(JsonElement response)
    {
        var project = response.GetProperty("project");
        projectDigest = RequiredString(response, "project_digest");
        projectTask = RequiredString(project, "task");
        PropertyChanged?.Invoke(this, new(nameof(TaskLabel)));
        ProjectDirectory = RequiredString(project, "project_dir");
        ProjectName = RequiredString(project, "name");
        ProjectPath = RequiredString(project, "filepath");
        SetExportCheckpoint(null);
        Best = "";
        CheckpointPath = "";
        Training.SetProject(projectTask, project.GetProperty("data").GetProperty("class_names")
            .EnumerateArray().Select(value => value.GetString() ?? "").ToArray());
        var saved = TrainingDashboardState.At(response, "training_dashboard");
        foreach (var run in project.GetProperty("runs").EnumerateArray().Reverse())
        {
            var path = run.GetProperty("checkpoint_path").GetString();
            if (path?.EndsWith(".pt", StringComparison.OrdinalIgnoreCase) != true || !System.IO.File.Exists(path))
                continue;
            ShowBest(run, saved);
            break;
        }
        PreviewPath = "";
        InferenceSummary = "";
        ExportPath = "";
        LatestExport = null;
        JobProgress = 0;
        LogText = "";
        NotifyWorkflowOptions();
        ProjectLoaded?.Invoke();
    }

    private async Task RunAsync(Func<Task> action)
    {
        if (!CanEdit)
            return;
        busy = true;
        NotifyWorkflowOptions();
        try { await action(); }
        catch (Exception error) { Status = error.Message; }
        finally
        {
            busy = false;
            NotifyWorkflowOptions();
        }
    }

    internal async Task<JsonElement> RequestAsync(string command, object? payload = null)
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        var response = await connection.SendAsync(command, payload, timeout.Token);
        return response.Payload ?? throw new InvalidOperationException("Python 엔진 응답이 비어 있습니다.");
    }

    private static string RequiredString(JsonElement record, string property) =>
        record.GetProperty(property).GetString() ?? throw new InvalidOperationException($"필수 응답 필드가 비어 있습니다. {property}");

    private static string TaskName(string task) => task switch
    {
        "classify" => "Classification",
        "detect" => "Object Detection",
        "segment" => "Segmentation",
        "anomaly" => "Anomaly Detection",
        "obb" => "Oriented Bounding Box",
        _ => task,
    };

    private void Set<T>(ref T field, T value, [CallerMemberName] string? name = null)
    {
        if (EqualityComparer<T>.Default.Equals(field, value))
            return;
        field = value;
        PropertyChanged?.Invoke(this, new(name));
    }
}
