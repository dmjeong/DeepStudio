using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private readonly record struct ShortcutChord(Key Key, ModifierKeys Modifiers = ModifierKeys.None)
    {
        public static ShortcutChord Read(KeyEventArgs e) => new(e.Key == Key.System ? e.SystemKey : e.Key, Keyboard.Modifiers);

        [JsonIgnore]
        public bool IsAssignable => Key != Key.None && Enum.IsDefined(Key) &&
            (Modifiers & ~(ModifierKeys.Control | ModifierKeys.Shift | ModifierKeys.Alt)) == 0 &&
            Key is not (Key.System or Key.ImeProcessed or Key.DeadCharProcessed or Key.LWin or Key.RWin or
                        Key.LeftCtrl or Key.RightCtrl or Key.LeftShift or Key.RightShift or Key.LeftAlt or Key.RightAlt or
                        Key.Escape or Key.Tab or >= Key.F1 and <= Key.F12) &&
            (Modifiers != ModifierKeys.None || Key is not (Key.Space or Key.Enter or Key.Back or Key.OemOpenBrackets or
                        Key.OemCloseBrackets or >= Key.D1 and <= Key.D9 or >= Key.NumPad1 and <= Key.NumPad9));

        [JsonIgnore]
        public string Label => (Modifiers.HasFlag(ModifierKeys.Control) ? "Ctrl+" : "") +
            (Modifiers.HasFlag(ModifierKeys.Shift) ? "Shift+" : "") + (Modifiers.HasFlag(ModifierKeys.Alt) ? "Alt+" : "") +
            (Key is >= Key.D0 and <= Key.D9 ? (Key - Key.D0).ToString() : Key switch
                { Key.Enter => "Enter", Key.OemOpenBrackets => "[", Key.OemCloseBrackets => "]", _ => Key.ToString() });
    }

    private sealed record ShortcutSpec(string Id, string Name, ShortcutChord Default);
    private static readonly ShortcutSpec[] CommonShortcuts =
    [
        new("select", "선택", new(Key.V)), new("pan", "누른 채로 화면 이동", new(Key.H)),
        new("grid", "격자 복제", new(Key.G)), new("overlay", "정답 오버레이", new(Key.O)),
        new("fit", "화면 맞춤", new(Key.D0)), new("actual", "원본 크기 1:1", new(Key.D1, ModifierKeys.Control)),
        new("wide", "넓게 보기 전환", new(Key.F, ModifierKeys.Control | ModifierKeys.Shift)),
        new("undo", "실행 취소", new(Key.Z, ModifierKeys.Control)), new("redo", "다시 실행", new(Key.Y, ModifierKeys.Control)),
        new("duplicate", "선택 복제", new(Key.D, ModifierKeys.Control)),
        new("delete", "선택 삭제", new(Key.Delete)), new("save", "정답 저장", new(Key.S, ModifierKeys.Control)),
        new("save_next", "정답 저장 후 다음", new(Key.Enter, ModifierKeys.Control)),
        new("review_next", "검수 완료 후 다음", new(Key.Enter, ModifierKeys.Control | ModifierKeys.Shift)),
        new("previous", "이전 이미지", new(Key.J)), new("next", "다음 이미지", new(Key.K)),
    ];
    private static readonly ShortcutSpec[] MaskShortcuts =
    [
        new("brush", "브러시", new(Key.B)), new("erase", "지우개", new(Key.E)),
        new("rectangle", "사각형", new(Key.R)),
        new("polygon", "다각형", new(Key.P)), new("fill", "연결 영역 채우기", new(Key.F)),
    ];
    private static readonly ShortcutSpec[] BoxShortcuts =
    [
        new("draw", "박스 그리기", new(Key.R)), new("erase", "클릭 삭제", new(Key.E)),
    ];

    private string shortcutTask = "";
    private Dictionary<string, ShortcutChord?> shortcutBindings = [];

    private static ShortcutSpec[] ShortcutSpecs(string task) =>
        [.. CommonShortcuts, .. (task == "segment" ? MaskShortcuts : BoxShortcuts)];

    private static string ShortcutPath(string task) => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DeepVisionStudio", "annotation-shortcuts", task + ".json");

    private void EnsureCanvasShortcuts()
    {
        if (shortcutTask == datasetTask)
            return;
        shortcutTask = datasetTask;
        if (!(datasetTask == "segment" || IsBoxTask))
        {
            shortcutBindings.Clear();
            return;
        }
        var specs = ShortcutSpecs(shortcutTask);
        shortcutBindings = specs.ToDictionary(spec => spec.Id, spec => (ShortcutChord?)spec.Default);
        try
        {
            string path = ShortcutPath(shortcutTask);
            if (File.Exists(path) && JsonSerializer.Deserialize<Dictionary<string, ShortcutChord?>>(File.ReadAllText(path)) is { } stored)
            {
                var bound = MergeBindings(specs, stored);
                if (ShortcutError(bound) is null)
                    shortcutBindings = bound;
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException) { }
        UpdateToolHints();
    }

    private static Dictionary<string, ShortcutChord?> MergeBindings(
        ShortcutSpec[] specs, Dictionary<string, ShortcutChord?> stored)
    {
        // Preserve all saved user bindings if a newly introduced default key is already taken.
        var occupied = specs.Where(item => stored.ContainsKey(item.Id))
            .Select(item => stored[item.Id]).OfType<ShortcutChord>().ToHashSet();
        return specs.ToDictionary(spec => spec.Id, spec => stored.TryGetValue(spec.Id, out var key)
            ? key : occupied.Contains(spec.Default) ? (ShortcutChord?)null : spec.Default);
    }

    private void UpdateToolHints()
    {
        void Hint(FrameworkElement tool, string id, string description)
        {
            var binding = IsLabeling ? shortcutBindings.GetValueOrDefault(id) : null;
            tool.ToolTip = binding is { } chord ? $"{description} · {chord.Label}" : description;
            ToolTipService.SetInitialShowDelay(tool, 1000);
        }

        Hint(WideCanvasButton, "wide", "목록과 도구 패널을 숨기거나 다시 표시합니다.");
        Hint(FitButton, "fit", "이미지 전체가 보이게 맞춥니다.");
        Hint(ActualSizeButton, "actual", "원본과 화면을 1:1로 표시합니다.");
        Hint(ShowOverlay, "overlay", "정답을 숨기거나 다시 표시합니다.");
        Hint(PreviousImage, "previous", "이전 이미지를 엽니다.");
        Hint(NextImage, "next", "다음 이미지를 엽니다.");
        Hint(UndoButton, "undo", "마지막 편집을 취소합니다.");
        Hint(RedoButton, "redo", "취소한 편집을 다시 적용합니다.");
        Hint(DuplicateMaskButton, "duplicate", "선택한 영역을 인접한 빈 공간에 복제합니다.");
        Hint(DuplicateBoxButton, "duplicate", "선택한 박스를 인접한 빈 공간에 복제합니다.");
        Hint(DeleteMaskButton, "delete", "선택한 영역을 지웁니다.");
        Hint(DeleteBoxButton, "delete", "선택한 박스를 지웁니다.");
        Hint(SaveButton, "save", "현재 이미지의 정답을 저장합니다.");
        Hint(WideSave, "save", "현재 이미지의 정답을 저장합니다.");
        Hint(SaveNextButton, "save_next", "정답을 저장하고 다음 이미지를 엽니다.");
        Hint(ReviewNextButton, "review_next", "검수를 완료하고 다음 이미지를 엽니다.");
        Hint(DrawBoxTool, "draw", datasetTask == "obb" ? "기준선의 양 끝과 높이를 지정합니다." : "대상을 감싸는 박스를 그립니다.");
        Hint(SelectMaskTool, "select", "이미지에서 편집할 영역을 선택합니다.");
        Hint(SelectBoxTool, "select", "박스를 선택하고 위치와 크기를 조절합니다.");
        Hint(BrushTool, "brush", "선택한 클래스로 칠합니다. [ 또는 ]로 크기를 바꿉니다.");
        Hint(EraseTool, "erase", "지우기 범위에 맞춰 칠한 픽셀을 지웁니다.");
        Hint(EraseBoxTool, "erase", "클릭한 박스를 삭제합니다.");
        Hint(RectangleTool, "rectangle", "드래그한 사각형 안을 채웁니다.");
        Hint(PolygonTool, "polygon", "꼭짓점을 찍고 Enter로 다각형을 완성합니다.");
        Hint(FillTool, "fill", "클릭한 지점의 연결 영역을 채웁니다.");
        Hint(MaskGridButton, "grid", "선택한 영역을 격자 간격으로 복제합니다.");
        Hint(BoxGridButton, "grid", "선택한 박스를 격자 간격으로 복제합니다.");
    }

    private static string? ShortcutError(Dictionary<string, ShortcutChord?> proposed)
    {
        var keys = proposed.Values.OfType<ShortcutChord>().ToArray();
        if (keys.Any(key => !key.IsAssignable))
            return "Space·Enter·Esc·Backspace·숫자·F1~F12·[ ]와 보조키 단독은 단축키로 지정할 수 없습니다.";
        return keys.Distinct().Count() == keys.Length ? null : "같은 키 조합을 두 작업에 지정할 수 없습니다.";
    }

    internal static void VerifyShortcutConfiguration()
    {
        foreach (string task in new[] { "segment", "detect", "obb" })
        {
            var defaults = ShortcutSpecs(task).ToDictionary(spec => spec.Id, spec => (ShortcutChord?)spec.Default);
            var keys = JsonSerializer.Deserialize<Dictionary<string, ShortcutChord?>>(JsonSerializer.Serialize(defaults));
            if (keys is null || ShortcutError(keys) is not null || keys.Any(pair => pair.Value != defaults[pair.Key]))
                throw new InvalidOperationException("라벨링 기본 단축키를 저장하거나 읽을 수 없습니다.");
            var previous = new Dictionary<string, ShortcutChord?>(defaults);
            previous.Remove("duplicate");
            previous["select"] = defaults["duplicate"];
            var migrated = MergeBindings(ShortcutSpecs(task), previous);
            if (migrated["select"] != defaults["duplicate"] || migrated["duplicate"] != null ||
                ShortcutError(migrated) is not null)
                throw new InvalidOperationException("기존 사용자 단축키를 보존하지 못했습니다.");
            QtProfile(keys);
            if (keys["review_next"] != new ShortcutChord(Key.Enter, ModifierKeys.Control) || ShortcutError(keys) is not null)
                throw new InvalidOperationException("Qt 검수 단축키 충돌");
            keys["save"] = keys["undo"];
            if (ShortcutError(keys) is null)
                throw new InvalidOperationException("중복 단축키를 막지 못했습니다.");
            keys["save"] = new ShortcutChord(Key.F1);
            if (ShortcutError(keys) is null)
                throw new InvalidOperationException("클래스 단축키 예약을 지키지 못했습니다.");
            keys["save"] = null;
            if (ShortcutError(keys) is not null)
                throw new InvalidOperationException("단축키를 비울 수 없습니다.");
        }
    }

    internal void EditBindings() => EditCanvasShortcuts(this, new RoutedEventArgs());

    private static void QtProfile(Dictionary<string, ShortcutChord?> draft)
    {
        draft["review_next"] = new ShortcutChord(Key.Enter, ModifierKeys.Control);
        draft["save_next"] = new ShortcutChord(Key.Enter, ModifierKeys.Control | ModifierKeys.Shift);
    }

    private void EditCanvasShortcuts(object sender, RoutedEventArgs e)
    {
        if (!(datasetTask == "segment" || IsBoxTask))
        {
            Note.Text = "분할·탐지 프로젝트에서 캔버스 단축키를 설정합니다.";
            return;
        }
        EnsureCanvasShortcuts();
        var specs = ShortcutSpecs(shortcutTask);
        var draft = new Dictionary<string, ShortcutChord?>(shortcutBindings);
        var fields = new Dictionary<string, TextBox>();
        var dialog = new Window { Owner = Window.GetWindow(this), Title = "라벨링 단축키", Width = 460, Height = 650,
            MinHeight = 380, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        var panel = new DockPanel { Margin = new(14) };
        var hint = new TextBlock { TextWrapping = TextWrapping.Wrap, Margin = new(0, 0, 0, 10),
            Text = "입력칸을 선택하고 원하는 키를 누르세요. Backspace는 할당을 지웁니다. 단축키는 캔버스에만 적용됩니다." };
        DockPanel.SetDock(hint, Dock.Top);
        panel.Children.Add(hint);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new(0, 8, 0, 0) };
        var defaults = new Button { Content = "기본값", Margin = new(0, 0, 6, 0) };
        var save = new Button { Content = "저장", Margin = new(0, 0, 6, 0) };
        var qt = new Button { Content = "Qt 호환", ToolTip = "Ctrl+Enter 검수 완료 · Ctrl+Shift+Enter 저장 후 다음", Margin = new(0,0,6,0) };
        buttons.Children.Add(qt);
        buttons.Children.Add(defaults);
        buttons.Children.Add(save);
        buttons.Children.Add(new Button { Content = "취소", IsCancel = true });
        DockPanel.SetDock(buttons, Dock.Bottom);
        panel.Children.Add(buttons);
        var warning = new TextBlock { TextWrapping = TextWrapping.Wrap };
        DockPanel.SetDock(warning, Dock.Bottom);
        panel.Children.Add(warning);
        var rows = new StackPanel();
        foreach (var spec in specs)
        {
            var editor = new TextBox { IsReadOnly = true, Text = draft[spec.Id]?.Label ?? "", Width = 130,
                HorizontalAlignment = HorizontalAlignment.Right, Margin = new(8, 0, 0, 0) };
            System.Windows.Automation.AutomationProperties.SetName(editor, spec.Name);
            editor.PreviewKeyDown += (_, args) =>
            {
                var key = ShortcutChord.Read(args);
                if (key.Key is Key.Tab or Key.Escape)
                    return;
                args.Handled = true;
                if (key.Key == Key.Back && key.Modifiers == ModifierKeys.None)
                    draft[spec.Id] = null;
                else if (!key.IsAssignable)
                    return;
                else
                    draft[spec.Id] = key;
                editor.Text = draft[spec.Id]?.Label ?? "";
                warning.Text = ShortcutError(draft) ?? "";
            };
            fields.Add(spec.Id, editor);
            var row = new DockPanel { Margin = new(0, 0, 0, 5) };
            DockPanel.SetDock(editor, Dock.Right);
            row.Children.Add(editor);
            row.Children.Add(new TextBlock { Text = spec.Name, VerticalAlignment = VerticalAlignment.Center });
            rows.Children.Add(row);
        }
        panel.Children.Add(new ScrollViewer { Content = rows, VerticalScrollBarVisibility = ScrollBarVisibility.Auto });
        qt.Click += (_, _) =>
        {
            QtProfile(draft);
            foreach (var id in new[] { "save_next", "review_next" })
                fields[id].Text = draft[id]?.Label ?? "";
            warning.Text = ShortcutError(draft) ?? "Ctrl+Enter 검수 완료 · Ctrl+Shift+Enter 저장 후 다음";
        };
        defaults.Click += (_, _) =>
        {
            foreach (var spec in specs)
            {
                draft[spec.Id] = spec.Default;
                fields[spec.Id].Text = spec.Default.Label;
            }
            warning.Text = "";
        };
        save.Click += (_, _) =>
        {
            if (ShortcutError(draft) is { } error)
            {
                warning.Text = error;
                return;
            }
            try
            {
                string path = ShortcutPath(shortcutTask);
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
                try
                {
                    File.WriteAllText(temporary, JsonSerializer.Serialize(draft));
                    File.Move(temporary, path, overwrite: true);
                }
                finally { File.Delete(temporary); }
                shortcutBindings = draft;
                UpdateToolHints();
                dialog.DialogResult = true;
            }
            catch (Exception writeError) when (writeError is IOException or UnauthorizedAccessException)
            {
                warning.Text = writeError.Message;
            }
        };
        dialog.Content = panel;
        if (dialog.ShowDialog() == true)
        {
            Note.Text = "캔버스 단축키를 저장했습니다.";
            Canvas.Focus();
        }
    }

    private bool ShortcutPanPressed()
    {
        EnsureCanvasShortcuts();
        return shortcutTask == datasetTask && shortcutBindings.GetValueOrDefault("pan") is { } key &&
            Keyboard.IsKeyDown(key.Key) && Keyboard.Modifiers == key.Modifiers;
    }

    private async Task RunCanvasShortcut(object sender, KeyEventArgs e)
    {
        if (!(datasetTask == "segment" || IsBoxTask) || loadedImage is null)
            return;
        var key = ShortcutChord.Read(e);
        if (datasetTask == "segment" && key.Modifiers == ModifierKeys.None && key.Key is Key.OemOpenBrackets or Key.OemCloseBrackets)
        {
            BrushRadius.Value = Math.Clamp(BrushRadius.Value + (key.Key == Key.OemOpenBrackets ? -1 : 1), BrushRadius.Minimum, BrushRadius.Maximum);
            e.Handled = true;
            return;
        }
        EnsureCanvasShortcuts();
        string? action = shortcutBindings.FirstOrDefault(pair => pair.Value == key).Key;
        if (action is null && key == new ShortcutChord(Key.Z, ModifierKeys.Control | ModifierKeys.Shift) &&
            shortcutBindings.GetValueOrDefault("redo") == new ShortcutChord(Key.Y, ModifierKeys.Control))
            action = "redo";
        if (action is null)
            return;
        e.Handled = true;
        if (e.IsRepeat && action is not ("next" or "previous"))
            return;
        switch (action)
        {
            case "select": (IsBoxTask ? SelectBoxTool : SelectMaskTool).IsChecked = true; break;
            case "brush": BrushTool.IsChecked = true; break;
            case "erase": (IsBoxTask ? EraseBoxTool : EraseTool).IsChecked = true; break;
            case "rectangle": RectangleTool.IsChecked = true; break;
            case "duplicate": DuplicateSelected(sender, e); break;
            case "polygon": PolygonTool.IsChecked = true; break;
            case "fill": FillTool.IsChecked = true; break;
            case "draw": DrawBoxTool.IsChecked = true; break;
            case "grid":
                var button = IsBoxTask ? BoxGridButton : MaskGridButton;
                if (button.IsEnabled) OpenAnnotationGrid(button, e);
                break;
            case "overlay": ShowOverlay.IsChecked = ShowOverlay.IsChecked != true; break;
            case "fit": FitToViewport(); break;
            case "actual": ActualSize(sender, e); break;
            case "wide": ToggleWideCanvas(sender, e); break;
            case "undo" when UndoButton.IsEnabled: Undo(sender, e); break;
            case "redo" when RedoButton.IsEnabled: Redo(sender, e); break;
            case "delete" when DeleteBoxButton.IsEnabled: DeleteBox(sender, e); break;
            case "delete" when DeleteMaskButton.IsEnabled: DeleteMaskComponent(sender, e); break;
            case "save": await SaveAnnotationAsync(); break;
            case "save_next" when SaveNextButton.IsEnabled: await SaveAndAdvanceAsync(false); break;
            case "review_next" when ReviewNextButton.IsEnabled: await SaveAndAdvanceAsync(true); break;
            case "previous": await SelectAdjacentCanvasImage(-1); break;
            case "next": await SelectAdjacentCanvasImage(1); break;
        }
    }

    private async Task SelectAdjacentCanvasImage(int offset)
    {
        if (loadedImage is not { } current)
            return;
        int index = FindImage(current.Path);
        if (index < 0)
            return;
        int next = index + offset;
        if (next >= source.Count && More.Visibility == Visibility.Visible)
            await ReadImagesAsync(true);
        if (source.ElementAtOrDefault(next) is { } image)
        {
            Images.SelectedItem = image;
            Images.ScrollIntoView(image);
        }
    }
}
