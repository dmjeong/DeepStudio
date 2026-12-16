using System.IO;
using System.Text.Json;
using DeepStudio.EngineClient;

namespace DeepStudio.App;

internal sealed record SegmentationTraining(int Epochs, int BatchSize, int InputSize, string Device, bool UseAmp);

internal sealed record ExportOptions(string Precision = "float32", int Opset = 17, bool DynamicBatch = false,
    bool Simplify = false, bool Fallback = false, bool ValidateImages = false, string? Validation = null,
    string? Calibration = null, int CalibrationCount = 16, int[]? Region = null, string? Merge = null);

internal sealed record StudioJobResult(string Id, string Status, JsonElement Output, string? ResultDirectory);

internal sealed class StudioJobCancelledException(string jobId) : OperationCanceledException("작업을 취소했습니다.")
{
    internal string JobId { get; } = jobId;
}

internal sealed class SegmentationWorkflow(EngineConnection engine, Action<bool>? activeChanged = null)
{
    private static readonly TimeSpan PollInterval = TimeSpan.FromMilliseconds(150);

    internal string? ActiveJobId { get; private set; }

    internal async Task<JsonElement> CreateAsync(string directory, string name, string[] labels, string task = "segment")
    {
        return await SendAsync("project_create", new { path = directory, name, task, class_names = labels });
    }

    internal Task<StudioJobResult> TrainAsync(
        string projectPath, string digest, SegmentationTraining settings, Action<JsonElement> onEvent) =>
        TrainAsync(projectPath, digest, new
        {
            model_id = "unet_lite", training_mode = "builtin_scratch", device = settings.Device,
            epochs = settings.Epochs, batch_size = settings.BatchSize, input_size = settings.InputSize,
            in_channels = 3, use_amp = settings.UseAmp,
        }, onEvent);

    internal Task<StudioJobResult> TrainAsync(
        string projectPath, string digest, object options, Action<JsonElement> onEvent) =>
        RunJobAsync(new { kind = "train", project_path = projectPath, project_digest = digest, threads = 4, options }, onEvent);

    internal Task<StudioJobResult> InferAsync(
        string projectPath, string checkpoint, string image, Action<JsonElement> onEvent) =>
        RunJobAsync(new
        {
            kind = "infer", project_path = projectPath, weights = checkpoint, images = new[] { image },
            device = "cpu", threads = 4, gradcam = false,
        }, onEvent);

    internal Task<StudioJobResult> ExportAsync(
        string projectPath, string checkpoint, string output, string? keyPath, Action<JsonElement> onEvent,
        ExportOptions? options = null, bool selectedCheckpoint = false)
    {
        options ??= new();
        return RunJobAsync(new
        {
            kind = "export", project_path = projectPath, weights = checkpoint, output,
            encryption_key_path = keyPath, selected_checkpoint = selectedCheckpoint,
            precision = options.Precision, opset = options.Opset, threads = 4, dynamic_batch = options.DynamicBatch,
            simplify = options.Simplify, dataset_validation = options.ValidateImages,
            validation_dir = options.ValidateImages ? options.Validation : null,
            calibration_dir = options.Precision == "int8" ? options.Calibration : null,
            calibration_count = options.Precision == "int8" ? options.CalibrationCount : 16,
            allow_precision_fallback = options.Precision == "float32" && options.Fallback, merge_with = options.Merge,
            overrides = options.Region is int[] region ? new { region_size = region } : null,
        }, onEvent);
    }

    internal Task<JsonElement> CreateKeyAsync(string path) => SendAsync("key_create", new { path });

    internal async Task CancelAsync()
    {
        if (ActiveJobId is string jobId)
            await SendAsync("cancel", new { job_id = jobId });
    }

    internal async Task<StudioJobResult> RunJobAsync(object options, Action<JsonElement> onEvent)
    {
        var created = await SendAsync("start", options);
        string id = created.GetProperty("id").GetString()
            ?? throw new InvalidDataException("작업 ID가 비어 있습니다.");
        ActiveJobId = id;
        try
        {
            activeChanged?.Invoke(true);
            long offset = 0;
            while (true)
            {
                var page = await SendAsync("read", new { job_id = id, offset });
                var events = page.GetProperty("events");
                foreach (var item in events.EnumerateArray())
                    onEvent(item);
                offset = page.GetProperty("offset").GetInt64();
                var job = page.GetProperty("job");
                var state = job.GetProperty("status").GetString();
                if (state is "running" or "cancelling")
                {
                    await Task.Delay(PollInterval);
                    continue;
                }
                if (events.GetArrayLength() == 250)
                    continue; // The worker buffer may still contain complete terminal events.
                if (state == "cancelled")
                    throw new StudioJobCancelledException(id);
                if (state != "completed")
                    throw new InvalidOperationException(job.TryGetProperty("error", out var detail) &&
                        !string.IsNullOrWhiteSpace(detail.GetString()) ? detail.GetString() :
                        $"작업 종료 상태: {state}");
                if (job.TryGetProperty("project_error", out var projectError) &&
                    !string.IsNullOrWhiteSpace(projectError.GetString()))
                    throw new InvalidOperationException(projectError.GetString());
                string? resultDir = page.TryGetProperty("result_dir", out var directory) ? directory.GetString() : null;
                return new(id, state, job.GetProperty("output"), resultDir);
            }
        }
        finally
        {
            ActiveJobId = null;
            activeChanged?.Invoke(false);
        }
    }

    private async Task<JsonElement> SendAsync(string command, object request) =>
        (await engine.SendAsync(command, request)).Payload
            ?? throw new InvalidDataException("Python 엔진 응답이 비어 있습니다.");
}
