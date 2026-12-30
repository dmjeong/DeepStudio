using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Windows;
using Microsoft.Win32;

namespace DeepStudio.App;

internal partial class RuntimeSetupWindow : Window
{
    private readonly EngineEnvironment engine;
    private readonly bool repairOnly;
    private bool busy;
    internal string? SelectedPython { get; private set; }

    internal RuntimeSetupWindow(EngineEnvironment engine, string? issue = null, bool repairOnly = false)
    {
        InitializeComponent();
        this.engine = engine;
        this.repairOnly = repairOnly;
        Closing += (_, e) => e.Cancel = busy;
        Report.Text = issue ?? "기본 실행 환경을 확인합니다.";
        Status.Text = repairOnly ? "변경 사항은 다음 실행부터 적용됩니다." : "실행 환경을 확인하세요.";
        if (issue == null)
        {
            Actions.Visibility = Visibility.Collapsed;
            Loaded += async (_, _) => await PrepareAsync("auto");
        }
    }

    private void SetBusy(bool running)
    {
        busy = running;
        Actions.IsEnabled = !running;
        if (!running) Actions.Visibility = Visibility.Visible;
        Bar.Visibility = running ? Visibility.Visible : Visibility.Collapsed;
    }

    internal static async Task VerifyRecoveryAsync(EngineEnvironment installed, string work)
    {
        // Never damage the running installation to test error presentation.
        var absent = new EngineEnvironment(Path.Combine(work, "missing-runtime"), work);
        var recovery = new RuntimeSetupWindow(absent, "missing", repairOnly: true);
        await recovery.PrepareAsync("auto");
        if (!recovery.Report.Text.Contains("ENV-01", StringComparison.Ordinal) ||
            recovery.SelectedPython != null || !recovery.Actions.IsEnabled)
            throw new IOException("Missing-runtime recovery actions were not offered.");
        var test = new RuntimeSetupWindow(installed, "test", repairOnly: true);
        await test.PrepareAsync("test");
        if (test.SelectedPython is null) throw new IOException(test.Report.Text);
    }

    private async void ChooseGpu(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFolderDialog { Title = "사내 GPU 팩 폴더 선택 · DeepStudio-GPU" };
        if (picker.ShowDialog(this) == true) await PrepareAsync("install", picker.FolderName);
    }

    private async void SelectCpu(object sender, RoutedEventArgs e) => await PrepareAsync("cpu");
    private async void Restore(object sender, RoutedEventArgs e) => await PrepareAsync("rollback");
    private async void Retry(object sender, RoutedEventArgs e) => await PrepareAsync("retry");
    private async void Test(object sender, RoutedEventArgs e) => await PrepareAsync("test");

    private async Task PrepareAsync(string mode, string? source = null)
    {
        SetBusy(true);
        Status.Text = "실행 환경 확인 중";
        Report.Text = "첫 실행에는 학습 연산과 저장을 검사합니다. GPU 팩 설치에는 수 분이 걸릴 수 있습니다.";
        bool launch = false;
        try
        {
            var helper = Path.Combine(engine.Root, "wpf_runtime.py");
            if (!File.Exists(engine.Bundled) || !File.Exists(helper) ||
                !File.Exists(Path.Combine(engine.Root, "runtime", "python", "python311.dll")) ||
                !File.Exists(Path.Combine(engine.Root, "runtime", "python", "msvcp140.dll")) ||
                !File.Exists(Path.Combine(engine.Root, "release-manifest.json")) ||
                !File.Exists(Path.Combine(engine.Root, "python", "studio_bridge", "__main__.py")))
                throw new IOException("ENV-01 · 기본 환경의 Python·VC++ DLL 또는 필수 파일이 없습니다. 아래에서 기본 환경을 복구하세요.");
            var info = new ProcessStartInfo(engine.Bundled)
            {
                WorkingDirectory = engine.Root, UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardOutput = true, RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
            };
            info.Environment.Remove("PYTHONPATH");
            info.Environment.Remove("PYTHONHOME");
            info.ArgumentList.Add("-B");
            info.ArgumentList.Add(helper);
            info.ArgumentList.Add(mode);
            if (source is not null)
            {
                info.ArgumentList.Add("--source");
                info.ArgumentList.Add(source);
            }
            using var process = Process.Start(info) ?? throw new IOException("ENV-01 · 전용 Python 실행 실패");
            using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(25));
            string text;
            try
            {
                var output = process.StandardOutput.ReadToEndAsync(timeout.Token);
                var messages = new StringBuilder();
                while (await process.StandardError.ReadLineAsync(timeout.Token) is { } line)
                {
                    messages.AppendLine(line);
                    Report.Text = messages.ToString();
                    Report.ScrollToEnd();
                }
                await process.WaitForExitAsync(timeout.Token);
                text = await output;
                if (process.ExitCode != 0)
                    throw new IOException(messages.Length == 0
                        ? $"ENV-01 · Python 또는 DLL 실행 실패 ({process.ExitCode})" : messages.ToString().Trim());
            }
            catch (OperationCanceledException)
            {
                if (!process.HasExited) process.Kill(entireProcessTree: true);
                throw new IOException("NET-04 · 설치 시간이 초과됐습니다. 로컬 폴더로 팩을 복사하고 다시 시도하세요.");
            }

            using var result = JsonDocument.Parse(text);
            var path = Path.GetFullPath(result.RootElement.GetProperty("python").GetString()!);
            var parent = Directory.GetParent(path)!;
            var cache = Path.Combine(Path.GetDirectoryName(engine.Root)!, "Accelerators", Path.GetFileName(engine.Root));
            if (!File.Exists(path) || (!path.Equals(engine.Bundled, StringComparison.OrdinalIgnoreCase) &&
                (!Path.GetFileName(path).Equals("python.exe", StringComparison.OrdinalIgnoreCase)
                 || !Regex.IsMatch(parent.Name, "^gpu-[0-9a-f]{12}$")
                 || !cache.Equals(parent.Parent?.FullName, StringComparison.OrdinalIgnoreCase))))
                throw new IOException("ENV-01 · 설치 경로를 확인하지 못했습니다.");
            SelectedPython = path;
            Status.Text = mode == "test" ? "연산 재검사 통과" : "실행 환경 준비 완료";
            Report.Text = result.RootElement.GetProperty("message").GetString() +
                (repairOnly && mode != "test" ? "\n다음 실행부터 적용됩니다. 현재 학습은 그대로 진행됩니다." : "");
            launch = !repairOnly && mode != "test";
        }
        catch (Exception error)
        {
            Status.Text = "실행 환경을 준비하지 못했습니다.";
            Report.Text = error.Message;
        }
        finally { SetBusy(false); }
        if (launch) DialogResult = true;
    }

    private async void Repair(object sender, RoutedEventArgs e)
    {
        SetBusy(true);
        try
        {
            using var current = Process.GetCurrentProcess();
            if (Process.GetProcessesByName(current.ProcessName).Any(p => p.Id != current.Id))
                throw new IOException("다른 DeepStudio 창에서 작업을 마치고 종료한 뒤 시작 메뉴의 DeepStudio Repair를 여세요.");
            var version = Path.GetFileName(engine.Root);
            using var registration = Registry.CurrentUser.OpenSubKey($@"Software\DeepStudio\WPF\{version}");
            if (!Guid.TryParse(registration?.GetValue("MsiProduct") as string, out var product))
                throw new IOException("설치 기록을 찾지 못했습니다. 해당 버전의 Setup을 다시 열어 복구를 선택하세요.");
            Status.Text = "Windows Installer에서 누락 파일 복구 중";
            // Restore missing files without closing other applications or restarting the workstation.
            var info = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "msiexec.exe"))
            {
                UseShellExecute = false, CreateNoWindow = true,
                ArgumentList = { "/fp", product.ToString("B"), "/passive", "/norestart", "MSIRESTARTMANAGERCONTROL=Disable" }
            };
            using var process = Process.Start(info) ?? throw new IOException("Windows Installer 실행 실패");
            await process.WaitForExitAsync();
            if (process.ExitCode == 3010)
                throw new IOException("기본 환경 파일 복구 후 재부팅이 필요합니다. 재부팅 후 다시 실행하세요.");
            if (process.ExitCode != 0)
                throw new IOException($"Windows Installer 오류 {process.ExitCode}. 원래 Setup 파일에서 복구를 선택하세요.");
            Status.Text = "복구 완료";
            Report.Text = "자동 설정 재시도로 다시 연결하세요. 파일이 손상된 경우 원래 Setup 파일에서 복구를 선택하세요.";
        }
        catch (Exception error)
        {
            Status.Text = "기본 환경 복구 안내";
            Report.Text = error.Message;
        }
        finally { SetBusy(false); }
    }

    private void SaveReport(object sender, RoutedEventArgs e)
    {
        var save = new SaveFileDialog { FileName = "DeepStudio-Runtime.txt", Filter = "진단 기록|*.txt" };
        if (save.ShowDialog(this) != true) return;
        try { File.WriteAllText(save.FileName, $"{DateTimeOffset.Now:O}\n{Status.Text}\n{Report.Text}\n", Encoding.UTF8); }
        catch (Exception error) { MessageBox.Show(this, error.Message, "진단 저장 실패"); }
    }
}
