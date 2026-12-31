using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;

namespace DeepStudio.App;

public partial class MainWindow
{
    private static readonly int[] DisplaySteps = [75, 80, 85, 90, 95, 100, 110, 125, 150];
    private static string ScaleFile => Path.Combine(Environment.GetFolderPath(
        Environment.SpecialFolder.LocalApplicationData), "DeepVisionStudio", "workspace-scale.txt");
    private int selectedScale; // 0 follows the available client area, in WPF device-independent units.
    private int appliedScale;
    private bool focusMode, restoreLog;

    private void InitializeDisplay()
    {
        if (!smokeTest)
        {
            var area = SystemParameters.WorkArea;
            Width = Math.Min(Width, area.Width);
            Height = Math.Min(Height, area.Height);
            WindowState = WindowState.Maximized;
            try
            {
                if (File.Exists(ScaleFile) && int.TryParse(File.ReadAllText(ScaleFile), out var saved)
                    && DisplaySteps.Contains(saved)) selectedScale = saved;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
        }
        ShellViewport.SizeChanged += (_, _) => ApplyDisplayScale();
        LogToggle.Checked += (_, _) => ApplyDisplayScale();
        LogToggle.Unchecked += (_, _) => ApplyDisplayScale();
    }

    private int ResolveScale(int preference)
    {
        double width = ShellViewport.ActualWidth, height = ShellViewport.ActualHeight;
        // Keep enough layout space for the editor and its docked panels. Never undo
        // the Windows DPI factor a second time. Narrow windows also use responsive pages.
        int logSpace = LogToggle.IsChecked == true ? 72 : 0;
        double fit = preference == 0
            ? Math.Min(1, Math.Min(width / 1200, height / (720 + logSpace)))
            : Math.Min(preference / 100d, Math.Min(width / 1024, height / (680 + logSpace)));
        return Math.Max(70, (int)Math.Floor(fit * 20 + .00001) * 5);
    }

    private void ApplyDisplayScale()
    {
        if (ShellViewport.ActualWidth <= 0 || ShellViewport.ActualHeight <= 0) return;
        var scale = ResolveScale(selectedScale);
        if (appliedScale != scale)
        {
            appliedScale = scale;
            ShellContent.LayoutTransform = scale == 100 ? Transform.Identity
                : new ScaleTransform(scale / 100d, scale / 100d);
            TextOptions.SetTextFormattingMode(ShellContent, scale == 100
                ? TextFormattingMode.Display : TextFormattingMode.Ideal);
        }
        LogView.Height = Math.Clamp(ShellViewport.ActualHeight * 100 / scale - 740, 60, 112);
        string label = selectedScale == 0 ? "자동" : selectedScale == scale ? "화면" : "맞춤";
        ScaleButton.Content = $"{label} {scale}%  ▾";
        ScaleButton.ToolTip = (selectedScale > scale
            ? $"원하는 배율 {selectedScale}% · 창을 넓히면 자동으로 복원됩니다.\n" : "") +
            "메뉴와 작업 화면 크기 · Ctrl+Alt+0 자동 조정\n사진 1:1 배율은 이미지 도구에서 설정하세요.";
    }

    private void SelectDisplayScale(int value)
    {
        selectedScale = value;
        ApplyDisplayScale();
        if (smokeTest) return;
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(ScaleFile)!);
            File.WriteAllText(ScaleFile, value.ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            MessageBox.Show(this, $"현재 창에는 적용했지만 다음 실행을 위한 설정 저장에 실패했습니다.\n{ex.Message}", "화면 크기");
        }
    }

    private void StepDisplayScale(int direction)
    {
        int next = direction > 0 ? DisplaySteps.FirstOrDefault(s => s > appliedScale)
            : DisplaySteps.LastOrDefault(s => s < appliedScale);
        if (next > 0) SelectDisplayScale(next);
    }

    private void ShowDisplayMenu(object sender, RoutedEventArgs e)
    {
        var menu = new ContextMenu { PlacementTarget = ScaleButton, Placement = PlacementMode.Bottom };
        foreach (int step in DisplaySteps.Prepend(0))
        {
            var item = new MenuItem
            {
                Header = step == 0 ? $"창에 맞춰 자동 조정  ({ResolveScale(0)}%)"
                    : step == 100 ? "100%   Windows 기본 배율" : $"{step}%",
                IsCheckable = true, IsChecked = selectedScale == step
            };
            item.Click += (_, _) => SelectDisplayScale(step);
            menu.Items.Add(item);
            if (step == 0) menu.Items.Add(new Separator());
        }
        menu.IsOpen = true;
    }

    private void ToggleFocusMode(object sender, RoutedEventArgs e)
    {
        focusMode = !focusMode;
        if (focusMode) restoreLog = LogToggle.IsChecked == true;
        LogToggle.IsChecked = !focusMode && restoreLog;
        FocusButton.Content = focusMode ? "메뉴 복원" : "집중 보기";
        Navigation.Visibility = StatusPanel.Visibility = focusMode ? Visibility.Collapsed : Visibility.Visible;
        NavigationRow.Height = new GridLength(focusMode ? 0 : 40);
        StatusRow.Height = new GridLength(focusMode ? 0 : 26);
    }
}
