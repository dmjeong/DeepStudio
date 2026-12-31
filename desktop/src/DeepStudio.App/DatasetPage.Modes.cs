using System.IO;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Threading;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private bool SupportsLabels => datasetTask == "segment" || IsBoxTask;
    private bool IsLabeling => SupportsLabels && LabelTab.IsChecked == true;
    internal bool IsManaging => !IsLabeling && DatasetExplorer.Visibility == Visibility.Visible;
    private Task openingLabel = Task.CompletedTask;

    private void InitializeDatasetModes()
    {
        // Keep the editor mounted so switching to the file table does not lose an unsaved draft.
        foreach (var button in Descendants(this).OfType<ButtonBase>())
        {
            ToolTipService.SetInitialShowDelay(button, 1000);
            ToolTipService.SetBetweenShowDelay(button, 0);
            ToolTipService.SetShowOnDisabled(button, true);
            if (button.ToolTip is not null) continue;
            var name = AutomationProperties.GetName(button);
            if (!string.IsNullOrWhiteSpace(name)) button.ToolTip = name;
            else if (button.Content is string caption) button.ToolTip = caption;
        }

        static IEnumerable<DependencyObject> Descendants(DependencyObject parent)
        {
            foreach (var child in LogicalTreeHelper.GetChildren(parent).OfType<DependencyObject>())
            {
                yield return child;
                foreach (var nested in Descendants(child)) yield return nested;
            }
        }
    }

    private string DatasetHint() => datasetTask switch
    {
        "" => "프로젝트를 만들거나 열어 주세요.",
        "classify" => "분류  ·  클래스를 고르고 해당 이미지 또는 폴더를 가져오세요.",
        "anomaly" => "이상 탐지  ·  Train에는 정상 이미지만, Test에는 정상과 불량을 넣으세요.",
        _ when !IsLabeling && IsDirty => "저장하지 않은 정답이 있습니다. 라벨링 탭에서 이어서 편집할 수 있습니다.",
        _ when !IsLabeling => "Ctrl·Shift로 여러 파일 선택   ·   더블클릭 또는 Enter로 라벨링 열기   ·   이동할 때 정답도 함께 이동합니다.",
        _ when loadedImage is null => "데이터 관리에서 이미지를 가져오세요.",
        _ when Classes.Items.Count == 0 => "데이터 관리에서 클래스를 먼저 추가하세요.",
        "detect" => "객체 탐지  ·  각 대상을 감싸는 사각형을 그리세요.",
        "obb" => "회전 상자  ·  기준선의 양 끝과 높이를 차례로 지정하세요.",
        _ => "영역 분할  ·  클래스를 선택한 뒤 결함 영역을 칠하세요. 표시하지 않은 영역은 배경입니다."
    };

    private void DatasetModeChanged(object sender, RoutedEventArgs e)
    {
        if (!editorReady) return;
        SetWideCanvas(false);
        ApplyDatasetMode();
        if (IsLabeling)
        {
            ToolScroll.ScrollToTop();
            openingLabel = OpenSelectedLabelAsync();
        }
        else if (loadedImage is not null)
        {
            int index = FindImage(loadedImage.Path);
            if (index >= 0 && LastSelectedFile != source[index])
            {
                Files.SelectedItem = source[index];
                Files.ScrollIntoView(source[index]);
            }
            if (Note.Text.StartsWith("Ctrl + 휠")) Note.Text = "";
        }
        UpdateControls();
    }

    private void ApplyDatasetMode()
    {
        var spatial = SupportsLabels ? Visibility.Visible : Visibility.Collapsed;
        var edit = IsLabeling ? Visibility.Visible : Visibility.Collapsed;
        LabelTab.Visibility = EditHistory.Visibility = ShowOverlay.Visibility =
            OpacityLabel.Visibility = OverlayOpacity.Visibility = spatial;
        LabelDraft.Visibility = SnapGuides.Visibility = ShortcutSettingsButton.Visibility =
            UndoButton.Visibility = RedoButton.Visibility = ReviewTools.Visibility = edit;
        DatasetExplorer.Visibility = IsLabeling ? Visibility.Collapsed : Visibility.Visible;
        LabelWorkspace.Visibility = PaneCommands.Visibility = edit;
        OpenLabelEditor.Visibility = spatial;
        BrowseVal.Visibility = datasetTask == "anomaly" ? Visibility.Collapsed : Visibility.Visible;
        RegionSource.Visibility = spatial;
        DestinationCaption.Text = SupportsLabels ? "대상 영역 클래스" : "대상 클래스 · 가져오기";
        ChangeImageClassButton.Content = SupportsLabels ? "선택 파일의 영역 변경" : "선택 파일의 클래스 이동";
        RegionHint.Text = SupportsLabels ? "지정한 클래스의 영역만 바뀝니다. 다른 클래스는 유지합니다." : "";
        RegionHint.Visibility = spatial;
        SetWideCanvas(false);
        MaskTools.Visibility = IsLabeling && datasetTask == "segment" ? Visibility.Visible : Visibility.Collapsed;
        BoxTools.Visibility = IsLabeling && IsBoxTask ? Visibility.Visible : Visibility.Collapsed;
        ClassSelectionTitle.Text = IsImageClassTask ? "이미지 클래스" : "영역 클래스";
        AutomationProperties.SetName(Classes, ClassSelectionTitle.Text);
        DatasetHeading.Text = datasetTask switch
        {
            "classify" => "분류 데이터셋",
            "anomaly" => "이상 탐지 데이터셋",
            _ when !IsLabeling => "선택한 이미지",
            "segment" => "분할 정답 편집",
            "detect" => "탐지 박스 편집",
            _ => "회전 박스 편집"
        };
        UpdateToolHints();
        ModeHint.Text = DatasetHint();
    }

    private void FocusLabelCanvas()
    {
        if (!IsLabeling || !IsVisible) return;
        // Let the radio button finish handling its click before moving keyboard focus.
        Dispatcher.InvokeAsync(() =>
        {
            if (!IsLabeling || !Canvas.IsVisible || loading || loadedImage is null) return;
            if (Keyboard.FocusedElement is TextBoxBase field && field.IsDescendantOf(this) && field.IsVisible) return;
            FocusManager.SetFocusedElement(FocusManager.GetFocusScope(Canvas), Canvas);
            Canvas.Focus();
        }, DispatcherPriority.Input);
    }

    internal void CheckManagementLayout()
    {
        foreach (FrameworkElement item in new FrameworkElement[]
            { ManageTab, LabelTab, Files, PreviewPanel, ExplorerPreview, BrowseTrain, BrowseVal, BrowseTest, ImportButton, ImportFolderButton, MoveTrain, MoveValidation, MoveTest })
            MainWindow.CheckVisible(item, this);
        if (!IsManaging || LabelWorkspace.IsVisible || Viewport.IsVisible || Images.IsVisible || MaskTools.IsVisible || BoxTools.IsVisible || ReviewTools.IsVisible ||
            MoveTrain.IsEnabled || !MoveValidation.IsEnabled || !MoveTest.IsEnabled)
            throw new InvalidDataException("Train 관리 화면의 이동 대상이나 라벨 도구가 올바르지 않습니다.");
    }

    private async Task EnterLabelModeForSmokeAsync()
    {
        LabelTab.IsChecked = true;
        await openingLabel;
        await System.Windows.Threading.Dispatcher.Yield(DispatcherPriority.ContextIdle);
        if (!IsLabeling || !Canvas.IsVisible ||
            !ReferenceEquals(FocusManager.GetFocusedElement(FocusManager.GetFocusScope(Canvas)), Canvas) ||
            (Window.GetWindow(this)?.IsActive == true && !Canvas.IsKeyboardFocusWithin))
            throw new InvalidDataException("라벨링 진입 후 단축키를 받을 캔버스에 포커스가 없습니다.");

        // Exercise a custom tool binding without touching the user's saved shortcut file.
        var action = IsBoxTask ? "draw" : "brush";
        var tool = IsBoxTask ? DrawBoxTool : BrushTool;
        var saved = shortcutBindings[action];
        try
        {
            shortcutBindings[action] = new ShortcutChord(Key.U, ModifierKeys.Alt);
            UpdateToolHints();
            if (tool.ToolTip?.ToString()?.Contains("Alt+U", StringComparison.Ordinal) != true)
                throw new InvalidDataException("라벨 도구 도움말에 사용자 단축키가 반영되지 않았습니다.");
            shortcutBindings[action] = null;
            UpdateToolHints();
            if (tool.ToolTip?.ToString()?.Contains("Alt+U", StringComparison.Ordinal) != false)
                throw new InvalidDataException("해제한 라벨 단축키가 도움말에 남았습니다.");
        }
        finally
        {
            shortcutBindings[action] = saved;
            UpdateToolHints();
        }
    }

    private void VerifyDatasetModes()
    {
        var selection = Images.SelectedItem;
        var label = Classes.SelectedItem;
        var original = ImageSource.Source;
        var origin = draftOrigin;
        var wasDirty = IsDirty;
        var editor = mask;
        var boxes = boxEditing;
        if (editor is not null)
        {
            OpenAnnotationGrid(MaskGridButton, new RoutedEventArgs());
            if (gridPickMask is null) throw new InvalidDataException("격자 기준 선택이 시작되지 않았습니다.");
        }
        ManageTab.IsChecked = true;
        if (gridPickMask is not null) throw new InvalidDataException("데이터 관리 탭에 격자 선택이 남았습니다.");
        if (!IsManaging || LabelWorkspace.IsVisible || Viewport.IsVisible || Images.IsVisible || MaskTools.IsVisible || BoxTools.IsVisible || MoveTest.IsEnabled)
            throw new InvalidDataException("편집한 원본을 저장 전에 이동할 수 있습니다.");
        LabelTab.IsChecked = true;
        var tool = IsBoxTask ? DrawBoxTool : BrushTool;
        if (!IsLabeling || (MaskTools.Visibility != Visibility.Visible && BoxTools.Visibility != Visibility.Visible)
            || IsDirty != wasDirty || !ReferenceEquals(Images.SelectedItem, selection) ||
            !ReferenceEquals(Classes.SelectedItem, label) || !ReferenceEquals(original, ImageSource.Source) ||
            !ReferenceEquals(editor, mask) || !ReferenceEquals(boxes, boxEditing) || draftOrigin != origin ||
            ToolTipService.GetInitialShowDelay(tool) != 1000 || string.IsNullOrWhiteSpace(tool.ToolTip?.ToString()))
            throw new InvalidDataException("편집 탭 전환 중 원본·선택·초안 또는 도움말이 사라졌습니다.");
    }
}
