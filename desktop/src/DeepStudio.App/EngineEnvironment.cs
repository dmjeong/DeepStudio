using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Text;

namespace DeepStudio.App;

internal sealed class EngineEnvironment(string root, string settingsFolder)
{
    internal string Root => root;
    internal string? StateDirectory => Environment.GetEnvironmentVariable("DEEPSTUDIO_STATE_DIR");
    internal string SetupFile => Path.Combine(root, "desktop", "Setup-Python.bat");
    internal string SetupPython => Path.Combine(root, "desktop", "artifacts", "python-env", "Scripts", "python.exe");
    internal string Bundled => Path.Combine(root, "runtime", "python", "python.exe");
    internal bool IsInstalled => File.Exists(Path.Combine(root, "release-manifest.json")) || File.Exists(Bundled);

    private static bool HasBridge(string path) =>
        File.Exists(Path.Combine(path, "python", "studio_bridge", "__main__.py"));

    internal static EngineEnvironment Locate()
    {
        string? path = Environment.GetEnvironmentVariable("DEEPSTUDIO_ROOT")?.Trim().Trim('"');
        // An installer includes its own engine and must not pick up a developer checkout.
        if (File.Exists(Path.Combine(AppContext.BaseDirectory, "release-manifest.json")) ||
            File.Exists(Path.Combine(AppContext.BaseDirectory, "runtime", "python", "python.exe")))
            path = AppContext.BaseDirectory;
        if (string.IsNullOrWhiteSpace(path))
        {
            for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir != null; dir = dir.Parent)
            {
                if (!HasBridge(dir.FullName)) continue;
                path = dir.FullName;
                break;
            }
        }
        if (string.IsNullOrWhiteSpace(path) || !Path.IsPathFullyQualified(path) ||
            (!HasBridge(path) && !string.Equals(path, AppContext.BaseDirectory, StringComparison.OrdinalIgnoreCase)))
            throw new DirectoryNotFoundException("python\\studio_bridge 폴더를 찾지 못했습니다. 저장소 안에서 실행하거나 " +
                "DEEPSTUDIO_ROOT에 desktop과 python 폴더가 함께 있는 저장소 경로를 지정하세요.");
        return new(Path.TrimEndingDirectorySeparator(Path.GetFullPath(path)),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "DeepStudio WPF", "Python"));
    }

    // Keep the developer's choice local to this Windows user and this checkout.
    private string Preference => Path.Combine(settingsFolder,
        Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(root.ToUpperInvariant()))) + ".txt");

    internal void Remember(string path)
    {
        Directory.CreateDirectory(settingsFolder);
        File.WriteAllText(Preference, path);
    }

    private string? Remembered()
    {
        try { return File.Exists(Preference) ? File.ReadAllText(Preference).Trim() : null; }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return null; }
    }

    internal IEnumerable<string> Candidates()
    {
        string? configured = Environment.GetEnvironmentVariable("DEEPSTUDIO_PYTHON")?.Trim().Trim('"');
        if (!string.IsNullOrWhiteSpace(configured)) yield return configured;
        if (Remembered() is { Length: > 0 } saved) yield return saved;
        if (!string.IsNullOrWhiteSpace(configured)) yield break;
        yield return SetupPython;
        foreach (string sub in new[] { "", "gui", "desktop", "python" })
            foreach (string folder in new[] { ".venv", "venv" })
                yield return Path.Combine(root, sub, folder, "Scripts", "python.exe");
        if (Environment.GetEnvironmentVariable("VIRTUAL_ENV") is { Length: > 0 } active)
            yield return Path.Combine(active, "Scripts", "python.exe");
        if (Environment.GetEnvironmentVariable("CONDA_PREFIX") is { Length: > 0 } conda)
            yield return Path.Combine(conda, "python.exe");

        // Ignore relative entries and Store aliases, which can open the Store instead of Python.
        foreach (string part in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator))
        {
            var directory = part.Trim().Trim('"');
            if (!Path.IsPathFullyQualified(directory) ||
                Path.GetFileName(Path.TrimEndingDirectorySeparator(directory)).Equals("WindowsApps", StringComparison.OrdinalIgnoreCase))
                continue;
            yield return Path.Combine(directory, "python.exe");
        }
    }

    internal async Task<string> FindPythonAsync(string? selected = null)
    {
        if (IsInstalled)
            return File.Exists(Bundled) ? Bundled :
                throw new FileNotFoundException("설치된 Python 파일이 없습니다. DeepStudio 설치 파일에서 복구를 실행하세요.", Bundled);

        IEnumerable<string> paths = selected is null ? Candidates() : [selected];
        string? problem = null;
        foreach (string path in paths.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (!Path.IsPathFullyQualified(path) || !File.Exists(path)) continue;
            string? error = await ProbeAsync(path);
            if (error is null) return path;
            problem ??= $"{path}\n{error}";
        }
        throw new FileNotFoundException(problem ?? (Environment.GetEnvironmentVariable("DEEPSTUDIO_PYTHON") is { Length: > 0 } value
            ? $"DEEPSTUDIO_PYTHON 파일을 찾지 못했습니다.\n{value}"
            : "학습과 추론에 사용할 Python 환경을 찾지 못했습니다."));
    }

    // Check package locations without loading PyTorch or initializing a GPU at every startup.
    private static async Task<string?> ProbeAsync(string path)
    {
        var info = new ProcessStartInfo(path)
        {
            UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true,
            RedirectStandardError = true, StandardOutputEncoding = Encoding.UTF8,
            WorkingDirectory = Path.GetDirectoryName(path)!
        };
        info.Environment.Remove("PYTHONPATH");
        info.Environment.Remove("PYTHONHOME");
        info.ArgumentList.Add("-B");
        info.ArgumentList.Add("-X");
        info.ArgumentList.Add("utf8");
        info.ArgumentList.Add("-c");
        info.ArgumentList.Add("""
            import sys, importlib.util
            if sys.version_info < (3, 11) or sys.maxsize <= 2**32:
                print("Python 3.11 이상 64비트가 필요합니다.")
            else:
                missing = [m for m in ("torch", "torchvision", "numpy", "cv2", "PIL", "psutil") if not importlib.util.find_spec(m)]
                print("필수 패키지가 없습니다. " + ", ".join(missing) if missing else "DVS_READY")
            """);
        try
        {
            using var process = Process.Start(info);
            if (process is null) return "Python을 실행할 수 없습니다.";
            using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(8));
            var stdout = process.StandardOutput.ReadToEndAsync(deadline.Token);
            var stderr = process.StandardError.ReadToEndAsync(deadline.Token);
            try
            {
                await process.WaitForExitAsync(deadline.Token);
                await Task.WhenAll(stdout, stderr);
                if (process.ExitCode != 0) return "Python 실행 실패. 가상환경의 기본 Python 설치를 확인하세요.";
                string message = stdout.Result.Trim().Split('\n')[^1];
                return message == "DVS_READY" ? null : message;
            }
            catch (OperationCanceledException)
            {
                if (!process.HasExited) process.Kill(entireProcessTree: true);
                return "Python 응답 시간이 초과됐습니다.";
            }
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or IOException or InvalidOperationException)
        {
            return ex.Message;
        }
    }
}
