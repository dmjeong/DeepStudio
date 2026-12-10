using System.IO;
using System.Windows;
using DeepStudio.EngineClient;

namespace DeepStudio.App;

public partial class ApplicationHost : Application
{
    protected override async void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        var smoke = e.Args is ["--smoke-test"];
        if (smoke)
        {
            try
            {
                var settings = EngineEnvironment.Resolve();
                await using var session = EngineConnection.Start(settings.PythonExecutable, settings.Root, settings.StateDirectory);
                var workspace = new Workspace(session);
                var window = new MainWindow(workspace);
                window.Show();
                await workspace.ConnectAsync();
                if (!workspace.Connected || workspace.Models.Count == 0)
                    throw new InvalidOperationException("WPF에서 Python 엔진 또는 모델 카탈로그를 읽지 못했습니다.");
                WriteSmokeLog($"WPF engine connected; {workspace.Models.Count} models");
                window.Close();
                Shutdown(0);
            }
            catch (Exception error)
            {
                WriteSmokeLog(error.ToString());
                Shutdown(1);
            }
            return;
        }

        try
        {
            var settings = EngineEnvironment.Resolve();
            await using var session = EngineConnection.Start(settings.PythonExecutable, settings.Root, settings.StateDirectory);
            var workspace = new Workspace(session);
            var window = new MainWindow(workspace);
            MainWindow = window;
            var closed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            window.Closed += (_, _) => closed.TrySetResult();
            window.Show();
            await workspace.ConnectAsync();
            await closed.Task;
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "DeepStudio", MessageBoxButton.OK, MessageBoxImage.Error);
        }

        Shutdown();
    }

    private static void WriteSmokeLog(string message)
    {
        var path = Environment.GetEnvironmentVariable("DEEPSTUDIO_SMOKE_LOG");
        if (!string.IsNullOrWhiteSpace(path))
            File.AppendAllText(path, message + Environment.NewLine);
    }
}
