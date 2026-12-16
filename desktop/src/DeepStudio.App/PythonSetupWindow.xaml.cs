using System.Diagnostics;
using System.IO;
using System.Windows;
using Microsoft.Win32;

namespace DeepStudio.App;

internal partial class PythonSetupWindow : Window
{
    private readonly EngineEnvironment engine;
    internal string? SelectedPython { get; private set; }

    internal PythonSetupWindow(EngineEnvironment engine, string error)
    {
        InitializeComponent();
        this.engine = engine;
        Reason.Text = error;
        Prepare.IsEnabled = File.Exists(engine.SetupFile);
    }

    private void Choose(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog
        {
            Title = "학습에 사용한 python.exe 선택",
            Filter = "Python 실행 파일 (python.exe)|python.exe",
            InitialDirectory = engine.Root
        };
        if (dialog.ShowDialog(this) != true) return;
        SelectedPython = dialog.FileName;
        DialogResult = true;
    }

    private async void RunSetup(object sender, RoutedEventArgs e)
    {
        Browse.IsEnabled = Prepare.IsEnabled = false;
        Progress.Text = "설치 창에 [완료]가 표시되면 아무 키나 누르세요. 자동으로 연결합니다.";
        Progress.Visibility = Visibility.Visible;
        try
        {
            using var setup = Process.Start(new ProcessStartInfo(engine.SetupFile)
            {
                UseShellExecute = true,
                WorkingDirectory = engine.Root
            }) ?? throw new IOException("설치 창을 시작하지 못했습니다.");
            await setup.WaitForExitAsync();
            if (!IsVisible) return;
            if (setup.ExitCode != 0 || !File.Exists(engine.SetupPython))
                throw new IOException("전용 환경을 준비하지 못했습니다. desktop\\Setup-Python.bat을 실행해 설치 오류를 확인하세요.");
            SelectedPython = engine.SetupPython;
            DialogResult = true;
        }
        catch (Exception error)
        {
            Reason.Text = error.Message;
            Progress.Visibility = Visibility.Collapsed;
            Browse.IsEnabled = Prepare.IsEnabled = true;
        }
    }
}
