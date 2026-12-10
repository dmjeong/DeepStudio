using System.IO;

namespace DeepStudio.App;

internal sealed record EngineEnvironment(string PythonExecutable, string Root, string? StateDirectory)
{
    internal static EngineEnvironment Resolve()
    {
        string? root = Environment.GetEnvironmentVariable("DEEPSTUDIO_ROOT");
        if (string.IsNullOrWhiteSpace(root))
        {
            for (var directory = new DirectoryInfo(AppContext.BaseDirectory);
                 directory != null; directory = directory.Parent)
            {
                if (File.Exists(Path.Combine(directory.FullName, "python", "studio_bridge", "__main__.py")))
                {
                    root = directory.FullName;
                    break;
                }
            }
        }

        if (string.IsNullOrWhiteSpace(root) || !Path.IsPathFullyQualified(root))
            throw new InvalidOperationException("DEEPSTUDIO_ROOT에 엔진 폴더의 전체 경로를 지정하세요.");
        if (!File.Exists(Path.Combine(root, "python", "studio_bridge", "__main__.py")))
            throw new FileNotFoundException("엔진 폴더 안에 python/studio_bridge가 없습니다.", root);

        var python = Environment.GetEnvironmentVariable("DEEPSTUDIO_PYTHON");
        if (string.IsNullOrWhiteSpace(python))
            python = new[]
            {
                Path.Combine(root, "runtime", "python", "python.exe"),
                Path.Combine(root, ".venv", "Scripts", "python.exe"),
            }.FirstOrDefault(File.Exists);

        if (string.IsNullOrWhiteSpace(python) || !Path.IsPathFullyQualified(python) || !File.Exists(python))
            throw new FileNotFoundException("DeepStudio 전용 Python을 준비하거나 DEEPSTUDIO_PYTHON에 python.exe 전체 경로를 지정하세요.", python);

        return new(python, root, Environment.GetEnvironmentVariable("DEEPSTUDIO_STATE_DIR"));
    }
}
