using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;

namespace DeepStudio.App;

public partial class MainWindow
{
    private sealed record StudioCommand(string Title, string Shortcut, Action Execute, string? Unavailable = null)
    {
        public string Label => Title + (Shortcut.Length == 0 ? "" : "    " + Shortcut)
            + (Unavailable is null ? "" : "    · " + Unavailable);
    }

    private IEnumerable<StudioCommand> AvailableActions()
    {
        for (var i = 0; i < Navigation.Items.Count; i++)
        {
            int page = i;
            yield return new($"이동   {((ListBoxItem)Navigation.Items[i]).Content}", "",
                () => Navigation.SelectedIndex = page);
        }
        string? needProject = workspace.CanCopyProject ? null : "프로젝트를 열고 진행 중인 작업을 마치세요";
        yield return new("프로젝트 열기", "Ctrl+O", () => OpenProject(this, new()), workspace.CanEdit ? null : "엔진 준비 중");
        yield return new("프로젝트와 정답 저장", "Ctrl+S", () => SaveProject(this, new()), needProject);
        yield return new("학습 전 실행 점검", "Ctrl+Shift+R", () => ProbeTraining(this, new()),
            Navigation.SelectedIndex == 2 && workspace.CanTrain ? null : "학습 화면에서 사용");
        yield return new("불러온 전체 이미지 추론", "Ctrl+Enter", () => _ = Review.RunLoadedAsync(),
            Navigation.SelectedIndex == 3 && workspace.CanEdit ? null : "추론 화면에서 사용");
        yield return new("현재 이미지 다시 추론", "Ctrl+Shift+I", () => _ = Review.RecheckAsync(),
            Navigation.SelectedIndex == 3 && workspace.CanEdit ? null : "추론 화면에서 사용");
        yield return new("선택한 실험 복제", "Ctrl+Shift+D", () => _ = Analysis.CloneSelectionAsync(),
            Navigation.SelectedIndex == 8 && workspace.CanTrain ? null : "모델 분석에서 실행 선택");
        yield return new("라벨링 단축키 설정 · Qt 호환", "", Dataset.EditBindings,
            Navigation.SelectedIndex == 1 && workspace.CanEdit ? null : "데이터셋에서 사용");
        yield return new("작업 로그 열기 / 닫기", "", () =>
        {
            if (focusMode) ToggleFocusMode(this, new());
            LogToggle.IsChecked = LogToggle.IsChecked != true;
        });
        yield return new(focusMode ? "집중 보기 종료" : "집중 보기", "F11", () => ToggleFocusMode(this, new()));
        yield return new("화면 크기 자동", "Ctrl+Alt+0", () => SelectDisplayScale(0));
        yield return new("화면 크게", "Ctrl+Alt++", () => StepDisplayScale(1));
        yield return new("화면 작게", "Ctrl+Alt+-", () => StepDisplayScale(-1));
        yield return new("Python · GPU 환경 진단 및 복구", "", RepairEnvironment, workspace.IsBusy ? "작업을 먼저 마치세요" : null);
    }

    private void RepairEnvironment()
    {
        if (workspace.IsBusy) return;
        try
        {
            if (Environment.ProcessPath is not string executable || Path.GetFileNameWithoutExtension(executable) == "dotnet")
                throw new InvalidOperationException("Windows 시작 메뉴의 DeepStudio 복구를 실행하세요.");
            Process.Start(new ProcessStartInfo(executable, "--repair") { UseShellExecute = false });
            MessageBox.Show(this, "복구 창에서 실행 환경을 변경하면 다음 앱 시작부터 적용됩니다.", "환경 진단");
        }
        catch (Exception error) { MessageBox.Show(this, error.Message, "환경 진단"); }
    }

    private void PreviewInferenceKey(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && Keyboard.Modifiers == ModifierKeys.Control)
            ShellKey(sender, e);
    }

    private void ShellKey(object sender, KeyEventArgs e)
    {
        // Bubbling keeps custom canvas bindings, Korean IME and input controls first.
        if (e.Handled || e.Key is Key.ImeProcessed or Key.DeadCharProcessed || !IsActive ||
            Keyboard.FocusedElement is TextBoxBase or PasswordBox or ComboBox) return;
        string shortcut = (Keyboard.Modifiers, e.Key == Key.System ? e.SystemKey : e.Key) switch
        {
            (ModifierKeys.None, Key.F11) => "F11",
            (ModifierKeys.Control | ModifierKeys.Alt, Key.D0 or Key.NumPad0) => "Ctrl+Alt+0",
            (ModifierKeys.Control | ModifierKeys.Alt, Key.OemPlus or Key.Add) => "Ctrl+Alt++",
            (ModifierKeys.Control | ModifierKeys.Alt, Key.OemMinus or Key.Subtract) => "Ctrl+Alt+-",
            (ModifierKeys.Control, Key.Enter) => "Ctrl+Enter",
            (ModifierKeys.Control, Key.K) => "search",
            (ModifierKeys.Control, Key.OemQuestion) => "help",
            (ModifierKeys.Control, Key.O) => "Ctrl+O",
            (ModifierKeys.Control, Key.S) => "Ctrl+S",
            (ModifierKeys.Control | ModifierKeys.Shift, Key.R) => "Ctrl+Shift+R",
            (ModifierKeys.Control | ModifierKeys.Shift, Key.I) => "Ctrl+Shift+I",
            (ModifierKeys.Control | ModifierKeys.Shift, Key.D) => "Ctrl+Shift+D",
            _ => ""
        };
        if (shortcut.Length == 0) return;
        e.Handled = true;
        if (e.IsRepeat) return;
        if (shortcut is "search" or "help") ShowCommands(sender, e);
        else AvailableActions().FirstOrDefault(a => a.Shortcut == shortcut && a.Unavailable is null)?.Execute();
    }

    private void ShowCommands(object sender, RoutedEventArgs e)
    {
        var commands = AvailableActions().ToArray();
        var dialog = new Window { Owner = this, Title = "명령 찾기와 단축키", Width = 600, Height = 520,
            MinWidth = 390, MinHeight = 280, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        var panel = new DockPanel { Margin = new(16) };
        var search = new TextBox { Margin = new(0, 0, 0, 12) };
        System.Windows.Automation.AutomationProperties.SetName(search, "명령 이름 또는 단축키 검색");
        var list = new ListBox { DisplayMemberPath = nameof(StudioCommand.Label), ItemsSource = commands, SelectedIndex = 0 };
        var hint = new TextBlock { Text = "Ctrl+K 명령 찾기    Ctrl+/ 단축키    Enter 실행    Esc 닫기", Margin = new(0, 10, 0, 0) };
        StudioCommand? selected = null;
        void Choose()
        {
            if (list.SelectedItem is not StudioCommand action) return;
            if (action.Unavailable is not null) { hint.Text = action.Unavailable; return; }
            selected = action;
            dialog.DialogResult = true;
        }
        DockPanel.SetDock(search, Dock.Top);
        DockPanel.SetDock(hint, Dock.Bottom);
        panel.Children.Add(search);
        panel.Children.Add(hint);
        panel.Children.Add(list);
        search.TextChanged += (_, _) =>
        {
            list.ItemsSource = commands.Where(a => a.Label.Contains(search.Text.Trim(), StringComparison.OrdinalIgnoreCase)).ToArray();
            list.SelectedIndex = list.Items.Count > 0 ? 0 : -1;
        };
        dialog.PreviewKeyDown += (_, key) =>
        {
            if (key.Key == Key.Escape) dialog.DialogResult = false;
            else if (key.Key == Key.Enter && !key.IsRepeat) Choose();
            else if ((key.Key is Key.Up or Key.Down) && list.Items.Count > 0)
            {
                list.SelectedIndex = Math.Clamp(list.SelectedIndex + (key.Key == Key.Up ? -1 : 1), 0, list.Items.Count - 1);
                list.ScrollIntoView(list.SelectedItem);
            }
            else return;
            key.Handled = true;
        };
        list.MouseDoubleClick += (_, ev) =>
        {
            if (ItemsControl.ContainerFromElement(list, ev.OriginalSource as DependencyObject) is ListBoxItem) Choose();
        };
        dialog.Content = panel;
        dialog.Loaded += (_, _) => search.Focus();
        if (dialog.ShowDialog() == true) selected?.Execute();
    }

    private async void ProbeTraining(object sender, RoutedEventArgs e)
    {
        if (workspace.CanTrain) await SubmitTrainingAsync(checkOnly: true);
    }

    private async Task CheckTrainingAsync(string model, Dictionary<string, object?> options)
    {
        try
        {
            var job = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "training_probe", project_path = workspace.ProjectPath,
                project_digest = workspace.DatasetDigest, options
            }, "학습 전 점검 · 실제 배치 한 번 실행");
            var report = job.Output;
            string memory = report.TryGetProperty("peak_mib", out var peak)
                ? $"\n시작 여유 {report.GetProperty("free_mib")} MiB   최대 할당 {peak} MiB   예약 {report.GetProperty("reserved_mib")} MiB" : "";
            string cuda = string.IsNullOrEmpty(Get(report, "cuda")) ? "" : "   CUDA " + Get(report, "cuda");
            string description = $"{model}   {Get(report, "name")} ({Get(report, "device")})\n" +
                $"PyTorch {Get(report, "torch")}{cuda}   요청 배치 {report.GetProperty("requested_batch")}" +
                memory + "\n" + Get(report, "note");
            if (report.TryGetProperty("suggested_batch", out var next))
                description += $"\n여유 메모리가 적습니다. 권장 배치 {next}로 다시 확인하세요.";
            if (report.TryGetProperty("devices", out var devices))
                foreach (var item in devices.EnumerateArray())
                {
                    var id = Get(item, "id");
                    if (!DeviceInput.Items.OfType<ComboBoxItem>().Any(option => Equals(option.Tag, id)))
                        DeviceInput.Items.Add(new ComboBoxItem { Tag = id, Content = id, ToolTip = Get(item, "name") });
                }
            ProbeStatus.Text = description;
            if (!smokeTest) MessageBox.Show(this, description, Enabled(report, "optimizer_step") ? "학습 점검 성공" : "장치 확인 결과");
        }
        catch (Exception error)
        {
            ProbeStatus.Text = error.Message;
            if (smokeTest) throw;
            MessageBox.Show(this, error.Message, "실행 점검 실패");
        }
    }
}
