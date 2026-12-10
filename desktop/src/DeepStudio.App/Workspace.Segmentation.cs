using System.IO;
using System.Text.Json;

namespace DeepStudio.App;

internal sealed partial class Workspace
{
    private SegmentationWorkflow? workflow;
    private SegmentationWorkflow Workflow => workflow ??= new(connection, active => CanCancel = active && !cancelRequested);
    private string projectDigest = "";
    private string projectTask = "";
    private string projectDirectory = "";
    private string checkpointPath = "";
    private string previewPath = "";
    private string inferenceSummary = "";
    private string exportPath = "";
    private string best = "";
    private string logText = "";
    private double jobProgress;
    private bool canCancel;
    private bool trackingTraining;

    public TrainingDashboardState Training { get; } = new();

    public string ProjectDirectory { get => projectDirectory; private set => Set(ref projectDirectory, value); }
    public string PreviewPath { get => previewPath; private set => Set(ref previewPath, value); }
    public string InferenceSummary { get => inferenceSummary; private set => Set(ref inferenceSummary, value); }
    internal string ExportConfigPath { get; private set; } = "";
    public string ExportPath { get => exportPath; private set => Set(ref exportPath, value); }
    public string Best { get => best; private set => Set(ref best, value); }
    public string LogText { get => logText; private set => Set(ref logText, value); }
    public double JobProgress { get => jobProgress; private set => Set(ref jobProgress, value); }
    public bool CanCancel
    {
        get => canCancel;
        private set
        {
            Set(ref canCancel, value);
            PropertyChanged?.Invoke(this, new(nameof(CanCancelProjectCopy)));
        }
    }
    public bool IsSegmentationProject => projectTask == "segment";
    public bool CanTrain => CanEdit && projectTask is "classify" or "segment" or "detect" or "anomaly";
    public bool CanDeploy => CanTrain && File.Exists(ExportCheckpointPath);
    public bool IsBusy => busy;
    public string CheckpointPath
    {
        get => checkpointPath;
        private set
        {
            Set(ref checkpointPath, value);
            PropertyChanged?.Invoke(this, new(nameof(ExportCheckpointPath)));
            PropertyChanged?.Invoke(this, new(nameof(CanDeploy)));
        }
    }

    internal Task CreateSegmentationAsync(string directory, string name, string[] classes) =>
        CreateProjectAsync(directory, name, classes, "segment");

    internal Task CreateProjectAsync(string directory, string name, string[] classes, string task) => RunAsync(async () =>
    {
        DisplayProject(await Workflow.CreateAsync(directory, name, classes, task));
        Status = "프로젝트를 만들었습니다.";
    });

    internal Task TrainSegmentationAsync(SegmentationTraining options) => RunAsync(async () =>
    {
        if (options.Epochs < 1 || options.BatchSize < 1 || options.InputSize < 16)
            throw new ArgumentException("에폭과 배치는 1 이상, 입력 크기는 16 이상으로 지정하세요.");

        await CompleteTrainingAsync("U-Net Lite 학습 중", () => Workflow.TrainAsync(ProjectPath, projectDigest, options, ReadEvent));
    });

    internal Task TrainModelAsync(string modelName, object options) => RunAsync(() =>
        CompleteTrainingAsync($"{modelName} 학습 중", () => Workflow.TrainAsync(ProjectPath, projectDigest, options, ReadEvent)));

    private async Task CompleteTrainingAsync(string message, Func<Task<StudioJobResult>> train)
    {
        BeginJob(message);
        Training.Reset();
        Best = "";
        trackingTraining = true;
        try
        {
            var run = (await train()).Output.GetProperty("runs").EnumerateArray().Last();
            var latest = await RequestAsync("project_open", new { path = ProjectPath });
            projectDigest = RequiredString(latest, "project_digest");
            var saved = latest.GetProperty("project").GetProperty("runs").EnumerateArray()
                .FirstOrDefault(item => RequiredString(item, "run_id") == RequiredString(run, "run_id"));
            if (saved.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException("Best는 저장됐지만 프로젝트에 학습 이력을 반영하지 못했습니다. 작업 로그를 확인하세요.");
            ShowBest(saved, TrainingDashboardState.At(latest, "training_dashboard"));
            JobProgress = 100;
            Status = "학습을 완료했습니다.";
        }
        finally { trackingTraining = false; }
    }

    internal Task InferSegmentationAsync(string image) => RunAsync(async () =>
    {
        BeginJob("CPU로 추론 중");
        PreviewPath = "";
        InferenceSummary = "";
        var result = await Workflow.InferAsync(ProjectPath, CheckpointPath, image, ReadEvent);
        if (result.ResultDirectory is not string directory)
            throw new InvalidDataException("분할 추론 결과 폴더가 없습니다.");
        using var document = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(directory, "0.json")));
        var record = document.RootElement;
        string selected = RequiredString(result.Output, "image_path");
        if (RequiredString(record, "status") == "error" || record.GetProperty("index").GetInt32() != 0 ||
            !string.Equals(RequiredString(record, "image_path"), selected, StringComparison.Ordinal))
            throw new InvalidDataException("작업에 제출한 원본과 추론 결과의 원본 식별자가 다릅니다.");
        PreviewPath = Path.Combine(directory, "0.thumb.png");
        var summary = RequiredString(record, "summary");
        var details = record.GetProperty("details");
        if (details.ValueKind == JsonValueKind.Object && details.TryGetProperty("pixel_counts", out var counts))
            summary += $" · {counts.EnumerateObject().Sum(item => item.Value.GetInt64()):N0} px";
        else if (record.GetProperty("score") is { ValueKind: JsonValueKind.Number } score)
            summary += $" · 점수 {score.GetDouble():0.0000}";
        if (!File.Exists(PreviewPath))
            throw new InvalidDataException("추론 미리보기가 없습니다.");
        InferenceSummary = $"{summary} · {record.GetProperty("elapsed_sec").GetDouble() * 1000:0.0} ms";
        JobProgress = 100;
        Status = "추론을 완료했습니다.";
    });

    internal Task ExportSegmentationAsync(string output, string? keyPath, ExportOptions? options = null) => RunAsync(async () =>
    {
        options ??= new();
        var weights = GetExportCheckpoint();
        BeginJob($"{options.Precision.ToUpperInvariant()} ONNX 검증과 내보내기 중");
        ExportPath = "";
        ExportConfigPath = "";
        var result = await Workflow.RunJobAsync(new
        {
            kind = "export", project_path = ProjectPath, weights, output, encryption_key_path = keyPath,
            selected_checkpoint = exportCheckpointOverride is not null,
            precision = options.Precision, opset = options.Opset, threads = 4, dynamic_batch = options.DynamicBatch,
            simplify = options.Simplify, dataset_validation = options.ValidateImages, validation_dir = options.Validation,
            calibration_dir = options.Calibration, calibration_count = options.CalibrationCount,
            allow_precision_fallback = options.Fallback, merge_with = options.Merge,
            overrides = options.Region is int[] region ? new { region_size = region } : null,
        }, ReadEvent);
        var path = RequiredString(result.Output, "output_path");
        if (!File.Exists(path))
            throw new FileNotFoundException("내보낸 모델 파일을 찾을 수 없습니다.", path);
        if (keyPath is not null && (!result.Output.TryGetProperty("encrypted", out var encrypted) ||
                                   !encrypted.GetBoolean()))
            throw new InvalidDataException("암호화 내보내기 완료 정보를 확인하지 못했습니다.");
        ExportPath = path;
        if (result.Output.TryGetProperty("config_path", out var config) && config.ValueKind == JsonValueKind.String)
            ExportConfigPath = config.GetString() ?? "";
        JobProgress = 100;
        Status = "내보내기를 완료했습니다.";
    });

    internal async Task ImportSegmentationImagesAsync(string split, string[] paths)
    {
        if (!CanEdit || !IsSegmentationProject)
            throw new InvalidOperationException("분할 프로젝트를 열고 진행 중인 작업을 먼저 완료하세요.");
        busy = true;
        NotifyWorkflowOptions();
        try
        {
            BeginJob("분할 이미지 가져오는 중");
            await Workflow.RunJobAsync(new
            {
                kind = "dataset_edit", project_path = ProjectPath, project_digest = projectDigest,
                edit = new { action = "import", target_split = split, paths },
            }, ReadEvent);
            var latest = await RequestAsync("project_open", new { path = ProjectPath });
            projectDigest = RequiredString(latest, "project_digest");
            JobProgress = 100;
            Status = "이미지 가져오기를 완료했습니다.";
        }
        finally
        {
            busy = false;
            NotifyWorkflowOptions();
        }
    }

    internal async Task<StudioJobResult> RunPrecisionBenchmarkAsync(object options, Action<JsonElement> onEvent)
    {
        if (!CanEdit)
            throw new InvalidOperationException("실행 중인 작업을 먼저 완료하세요.");
        busy = true;
        NotifyWorkflowOptions();
        try
        {
            BeginJob("CPU 실행기와 정밀도 비교 중");
            var result = await Workflow.RunJobAsync(options, onEvent);
            Status = "정밀도 비교를 완료했습니다.";
            return result;
        }
        catch (Exception error)
        {
            Status = error.Message;
            throw;
        }
        finally
        {
            busy = false;
            NotifyWorkflowOptions();
        }
    }

    internal Task CreateKeyAsync(string path) => RunAsync(async () =>
    {
        await Workflow.CreateKeyAsync(path);
        Status = $"암호 키를 만들었습니다. {path}";
    });

    internal async Task CancelAsync()
    {
        if (Workflow.ActiveJobId is not string id)
            return;
        cancelRequested = true;
        CanCancel = false;
        try
        {
            await Workflow.CancelAsync();
            if (Workflow.ActiveJobId == id)
                Status = "취소를 요청했습니다.";
        }
        catch (Exception error) { Status = error.Message; }
    }

    private void ShowBest(JsonElement run, JsonElement dashboard)
    {
        CheckpointPath = RequiredString(run, "checkpoint_path");
        var saved = TrainingDashboardState.At(dashboard, RequiredString(run, "run_id"));
        var metric = saved.ValueKind == JsonValueKind.Object
            ? TrainingDashboardState.At(saved, "value") : TrainingDashboardState.At(run, "best_metric");
        var metricName = RequiredString(run, "best_metric_name");
        var value = metricName != "unavailable" && TrainingDashboardState.Number(metric) is double number
            ? number.ToString("0.0000") : "미측정";
        Best = $"Best epoch {run.GetProperty("best_epoch").GetInt32()} · {TrainingDashboardState.Label(metricName)} {value}";
        Training.Restore(run, saved);
    }

    private void BeginJob(string message)
    {
        Status = message;
        JobProgress = 0;
        LogText = "";
    }

    private void ReadEvent(JsonElement item)
    {
        var name = RequiredString(item, "event");
        var args = item.GetProperty("args");
        if (name == "progress_updated" && args.GetArrayLength() >= 2 &&
            args[0].TryGetDouble(out var done) && args[1].TryGetDouble(out var total) && total > 0)
            JobProgress = Math.Clamp(100 * done / total, 0, 100);
        if (trackingTraining)
        {
            Training.Apply(name, args);
            if (name == "best_epoch_updated" && Training.BestEpoch is int epoch)
                Best = $"Best epoch {epoch}";
        }
        if (name == "log_message" && args.GetArrayLength() > 0)
        {
            var text = LogText + args[0].GetString() + Environment.NewLine;
            LogText = text.Length <= 24_000 ? text : text[^24_000..];
        }
    }

    private bool cancelRequested;

    private void NotifyWorkflowOptions()
    {
        PropertyChanged?.Invoke(this, new(nameof(CanEdit)));
        PropertyChanged?.Invoke(this, new(nameof(CanCopyProject)));
        PropertyChanged?.Invoke(this, new(nameof(CanTrain)));
        PropertyChanged?.Invoke(this, new(nameof(CanDeploy)));
        PropertyChanged?.Invoke(this, new(nameof(CanResetExportCheckpoint)));
        PropertyChanged?.Invoke(this, new(nameof(IsBusy)));
        if (!busy)
        {
            CanCancel = false;
            cancelRequested = false;
        }
    }
}
