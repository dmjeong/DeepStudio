using System.IO;

namespace DeepStudio.App;

internal sealed partial class Workspace
{
    // Tie retained manifests to this project's exact checkpoint, not just the architecture.
    private sealed record FileStamp(string Path, long Size, DateTime LastWrite)
    {
        internal static FileStamp? Read(string path)
        {
            if (string.IsNullOrEmpty(path)) return null;
            try
            {
                var file = new FileInfo(path);
                return file.Exists ? new(file.FullName, file.Length, file.LastWriteTimeUtc) : null;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return null; }
        }
    }

    private sealed record BenchmarkSource(string Project, FileStamp Checkpoint, string Region, FileStamp? Merge);
    private sealed record Manifest(FileStamp Json, FileStamp Graph)
    {
        internal string IfUnchanged() =>
            Json == FileStamp.Read(Json.Path) && Graph == FileStamp.Read(Graph.Path) ? Json.Path : "";
    }

    private BenchmarkSource? benchmarkSource;
    private readonly Dictionary<string, Manifest> benchmarkFiles = [];

    private BenchmarkSource? SourceOf(string path, ExportOptions options)
    {
        var merge = FileStamp.Read(options.Merge ?? "");
        if (options.Merge is not null && merge is null) return null;
        return FileStamp.Read(path) is { } checkpoint
            ? new(ProjectPath, checkpoint, string.Join(",", options.Region ?? []), merge) : null;
    }

    private void RememberExport(BenchmarkSource? source, ExportArtifacts export, string precision)
    {
        if (source != benchmarkSource || source is null)
            benchmarkFiles.Clear();
        benchmarkSource = source;
        if (source is null) return;
        string json = precision switch { "float16" => export.Fp16, "int8" => export.Int8, _ => export.Fp32 };
        if (FileStamp.Read(json) is { } manifest && FileStamp.Read(export.OutputPath) is { } graph)
            benchmarkFiles[precision] = new(manifest, graph);
    }

    internal ExportArtifacts? BenchmarkInputs(ExportOptions options)
    {
        if (LatestExport is null || benchmarkSource is null ||
            SourceOf(ExportCheckpointPath, options) != benchmarkSource) return null;
        string PathOf(string key) => benchmarkFiles.GetValueOrDefault(key)?.IfUnchanged() ?? "";
        return new(LatestExport.OutputPath, PathOf("float32"), PathOf("float16"), PathOf("int8"));
    }
}
