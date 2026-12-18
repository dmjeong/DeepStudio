using System.IO;

namespace DeepStudio.App;

internal sealed partial class Workspace
{
    private string? exportCheckpointOverride;

    public string ExportCheckpointPath => exportCheckpointOverride ?? CheckpointPath;
    public bool CanResetExportCheckpoint => CanTrain && exportCheckpointOverride is not null;

    internal void SetExportCheckpoint(string? path)
    {
        if (path is not null && !IsExportCheckpoint(path))
            throw new FileNotFoundException("학습된 PyTorch 체크포인트(.pt 또는 .pth)를 선택하세요.", path);
        Set(ref exportCheckpointOverride, path, nameof(ExportCheckpointPath));
        PropertyChanged?.Invoke(this, new(nameof(CanDeploy)));
        PropertyChanged?.Invoke(this, new(nameof(CanResetExportCheckpoint)));
    }

    private string GetExportCheckpoint()
    {
        if (projectTask is not ("classify" or "segment" or "detect" or "anomaly"))
            throw new InvalidOperationException("ONNX 내보내기를 지원하는 프로젝트를 여세요.");
        var path = ExportCheckpointPath;
        if (!IsExportCheckpoint(path))
            throw new FileNotFoundException("내보낼 체크포인트를 다시 선택하세요.", path);
        return path;
    }

    internal static bool IsExportCheckpoint(string? path) => File.Exists(path) &&
        (path.EndsWith(".pt", StringComparison.OrdinalIgnoreCase) ||
         path.EndsWith(".pth", StringComparison.OrdinalIgnoreCase));
}
