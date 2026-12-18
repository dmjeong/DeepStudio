using DeepStudio.App;
using static TransportChecks;

internal static class PythonChecks
{
    internal static async Task RunAsync(string python, string temp)
    {
        python = Path.GetFullPath(python);
        string root = Path.Combine(temp, "소스 폴더");
        string prefs = Path.Combine(temp, "설정");
        var engine = new EngineEnvironment(root, prefs);
        var names = new[] { "DEEPSTUDIO_PYTHON", "VIRTUAL_ENV", "CONDA_PREFIX", "PATH" };
        var before = names.ToDictionary(n => n, Environment.GetEnvironmentVariable);
        try
        {
            foreach (string n in names) Environment.SetEnvironmentVariable(n, null);
            await ExpectAsync<FileNotFoundException>(() => engine.FindPythonAsync());
            Environment.SetEnvironmentVariable("PATH", string.Join(Path.PathSeparator,
                "relative", Path.Combine(root, "WindowsApps"), Path.Combine(root, "path with spaces")));
            Environment.SetEnvironmentVariable("CONDA_PREFIX", Path.Combine(root, "conda"));
            Environment.SetEnvironmentVariable("VIRTUAL_ENV", Path.Combine(root, "active"));
            var paths = engine.Candidates().ToArray();
            Require(paths.Contains(Path.Combine(root, "gui", ".venv", "Scripts", "python.exe")), "PyCharm virtualenv");
            Require(paths.Contains(Path.Combine(root, "active", "Scripts", "python.exe")), "activated venv");
            Require(paths.Contains(Path.Combine(root, "conda", "python.exe")), "Conda");
            Require(paths.Contains(Path.Combine(root, "path with spaces", "python.exe")) &&
                !paths.Any(p => p.Contains("WindowsApps") || !Path.IsPathFullyQualified(p)), "safe PATH entries");
            Require(paths.First() == engine.SetupPython, "source setup environment");
            Environment.SetEnvironmentVariable("PATH", before["PATH"]);
            string missing = Path.Combine(root, "없는 파일", "python.exe");
            Environment.SetEnvironmentVariable("DEEPSTUDIO_PYTHON", missing);
            await ExpectAsync<FileNotFoundException>(() => engine.FindPythonAsync());
            Require(await engine.FindPythonAsync(python) == python, "manual selection recovers from stale variable");
            Require(!Directory.Exists(prefs), "probing does not persist a path");
            engine.Remember(python);
            Require(await new EngineEnvironment(root, prefs).FindPythonAsync() == python, "stored interpreter");
            Require(!new EngineEnvironment(root + "-other", prefs).Candidates().Contains(python), "checkout isolation");
            Environment.SetEnvironmentVariable("DEEPSTUDIO_PYTHON", $"\"{python}\"");
            Require(engine.Candidates().First() == python, "quoted path");
            Directory.CreateDirectory(root);
            File.WriteAllText(Path.Combine(root, "release-manifest.json"), "{}");
            await ExpectAsync<FileNotFoundException>(() => engine.FindPythonAsync());
            string bundled = Path.Combine(root, "runtime", "python", "python.exe");
            Directory.CreateDirectory(Path.GetDirectoryName(bundled)!);
            File.WriteAllText(bundled, "");
            Require(await engine.FindPythonAsync() == bundled, "installed app stays on its private runtime");
        }
        finally
        {
            foreach (var item in before) Environment.SetEnvironmentVariable(item.Key, item.Value);
        }
        Console.WriteLine("WPF Python discovery and saved choice checks passed.");
    }
}
