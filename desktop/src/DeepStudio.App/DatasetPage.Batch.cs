using System.IO;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private static string[] FolderImagePaths(string directory) =>
        Directory.EnumerateFiles(directory, "*", SearchOption.TopDirectoryOnly)
            .Where(path => Path.GetExtension(path).ToLowerInvariant() is ".jpg" or ".jpeg" or ".bmp" or ".png" or ".tif" or ".tiff")
            .Order(StringComparer.OrdinalIgnoreCase).ToArray();

    // Use a separate selector. Changing the editor's current image normally reloads
    // the canvas and may offer to discard drafts. A batch must never trigger that.
    private sealed record BatchChange(object Edit, string Description);

    private static BatchChange PrepareBatch(string task, string split, DatasetImage[] selected, string action,
        string target = "", string fromClass = "", string toClass = "")
    {
        if (selected.Length == 0 || selected.Select(row => row.Path).Distinct(StringComparer.OrdinalIgnoreCase).Count() != selected.Length)
            throw new InvalidDataException("중복 없이 이미지 한 장 이상을 선택하세요.");
        var paths = selected.Select(row => row.Path).ToArray();
        switch (action)
        {
            case "delete":
                return new(new { action, split, target_split = split, paths },
                    $"{split}의 원본 {paths.Length:N0}장과 연결된 정답을 백업 후 삭제");
            case "move":
                if (target == split || target is not ("train" or "val" or "test"))
                    throw new InvalidDataException("현재와 다른 분할을 선택하세요.");
                if (task == "anomaly" && (target == "val" || target == "train" && selected.Any(row => row.ClassName != "good")))
                    throw new InvalidDataException("이상검출 학습에는 정상(good) 이미지만 이동할 수 있습니다.");
                return new(new { action, split, target_split = target, paths },
                    $"원본 {paths.Length:N0}장과 연결된 정답을 {split} → {target} 이동");
            case "reclass":
                if (string.IsNullOrWhiteSpace(toClass))
                    throw new InvalidDataException("대상 클래스를 선택하세요.");
                if (task is "detect" or "obb")
                {
                    if (string.IsNullOrWhiteSpace(fromClass) || fromClass == toClass)
                        throw new InvalidDataException("원래 클래스와 다른 대상 클래스를 선택하세요.");
                    return new(new { action, split, target_split = split, paths, source_class = fromClass, class_name = toClass },
                        $"{split}에서 선택한 {paths.Length:N0}장 안의 모든 '{fromClass}' 박스를 '{toClass}'(으)로 변경");
                }
                // Raster-only reclassification strips mask object IDs, locks and visibility.
                if (task != "classify" && !(task == "anomaly" && split == "test"))
                    throw new InvalidDataException("현재 작업에서는 이미지 클래스를 변경할 수 없습니다.");
                paths = selected.Where(row => row.ClassName != toClass).Select(row => row.Path).ToArray();
                if (paths.Length == 0)
                    throw new InvalidDataException("선택한 이미지가 이미 대상 클래스에 속합니다.");
                return new(new { action, split, target_split = split, paths, class_name = toClass },
                    $"{split}에서 이미지 {paths.Length:N0}장을 '{toClass}'(으)로 변경");
            default:
                throw new InvalidDataException("일괄 편집 항목을 선택하세요.");
        }
    }

    private async void EditImageBatch(object sender, RoutedEventArgs e)
    {
        if (workspace is null || !BatchImagesButton.IsEnabled || IsDirty || loading || WorkspaceBusy())
            return;
        string project = loadedProject, split = loadedSplit, digest = workspace.DatasetDigest;
        var rows = source.ToArray();
        var labels = Classes.Items.OfType<Label>().Select(label => label.Name).ToArray();
        var targets = new[] { "train", "val", "test" }.Where(value => value != split &&
            !(datasetTask == "anomaly" && value == "val")).ToArray();
        var panel = new DockPanel { Margin = new Thickness(16) };
        var header = new StackPanel();
        DockPanel.SetDock(header, Dock.Top);
        panel.Children.Add(header);
        header.Children.Add(new TextBlock
        {
            Text = $"{split} · 현재 조건 {totalImages:N0}장 중 불러온 {rows.Length:N0}장만 표시\nCtrl로 여러 장, Shift로 범위를 선택합니다." +
                (rows.Length < totalImages ? " 더 필요하면 목록에서 ‘다음 이미지 불러오기’를 누르세요." : ""),
            TextWrapping = TextWrapping.Wrap,
        });
        var list = new ListBox { SelectionMode = SelectionMode.Extended, ItemsSource = rows, DisplayMemberPath = nameof(DatasetImage.Name) };
        AutomationProperties.SetName(list, "일괄 편집할 이미지");
        var commands = new StackPanel();
        DockPanel.SetDock(commands, Dock.Bottom);
        panel.Children.Add(commands);
        panel.Children.Add(list);
        var dialog = new Window
        {
            Owner = Window.GetWindow(this), Title = "데이터셋 일괄 편집", Content = panel,
            Width = 580, Height = 580, MinWidth = 530, MinHeight = 420,
            WindowStartupLocation = WindowStartupLocation.CenterOwner,
        };
        var selection = Row(header);
        AddButton(selection, "표시 목록 전체 선택", (_, _) => list.SelectAll());
        AddButton(selection, "선택 해제", (_, _) => list.UnselectAll());
        var counter = new TextBlock { Text = "0장 선택", VerticalAlignment = VerticalAlignment.Center };
        selection.Children.Add(counter);
        list.SelectionChanged += (_, _) => counter.Text = $"{list.SelectedItems.Count:N0}장 선택";
        BatchChange? change = null;
        var moves = Row(commands);
        var target = Choices(moves, "대상 분할", targets);
        AddButton(moves, "분할 이동", (_, _) => Confirm("move", Value(target)));
        if ((IsBoxTask && labels.Length >= 2) || datasetTask == "classify" || datasetTask == "anomaly" && split == "test")
        {
            var classes = Row(commands);
            var from = IsBoxTask ? Choices(classes, "원래 박스 클래스", labels) : null;
            if (from is not null) classes.Children.Add(new TextBlock { Text = "→  ", VerticalAlignment = VerticalAlignment.Center });
            var to = Choices(classes, "대상 클래스", labels);
            AddButton(classes, IsBoxTask ? "박스 클래스 변경" : "이미지 클래스 변경", (_, _) =>
                Confirm("reclass", fromClass: Value(from), toClass: Value(to)));
        }
        else if (datasetTask == "segment")
            commands.Children.Add(new TextBlock { Text = "분할 클래스는 개체를 선택한 뒤 편집하세요. 잠금과 개체 정보를 보존합니다.", TextWrapping = TextWrapping.Wrap });
        var footer = Row(commands);
        AddButton(footer, "선택 원본 및 정답 삭제", (_, _) => Confirm("delete"));
        footer.Children.Add(new Button { Content = "닫기", IsCancel = true });

        if (dialog.ShowDialog() != true || change is null)
            return;
        if (workspace.ProjectPath != project || loadedProject != project || workspace.DatasetDigest != digest ||
            loadedSplit != split || loading || WorkspaceBusy() || IsDirty)
        {
            Note.Text = "프로젝트나 편집 상태가 바뀌었습니다. 목록을 새로 고친 뒤 다시 선택하세요.";
            return;
        }
        // One worker request keeps all originals and their sidecars in a single rollback journal.
        await ApplyDatasetEditAsync(change.Edit, $"{change.Description} 완료");

        void Confirm(string action, string destination = "", string fromClass = "", string toClass = "")
        {
            var selected = list.SelectedItems.Cast<DatasetImage>().ToArray();
            BatchChange proposal;
            try { proposal = PrepareBatch(datasetTask, split, selected, action, destination, fromClass, toClass); }
            catch (InvalidDataException error) { MessageBox.Show(dialog, error.Message, "일괄 편집"); return; }
            string preview = string.Join("\n", selected.Take(5).Select(row => row.Name));
            if (selected.Length > 5) preview += $"\n외 {selected.Length - 5:N0}장";
            string prompt = $"{proposal.Description}\n\n{preview}\n\n프로젝트 상위의 .deep_studio_dataset_archive 폴더에 변경 전 파일을 보존합니다. 진행할까요?";
            if (MessageBox.Show(dialog, prompt, "일괄 편집 확인", MessageBoxButton.YesNo,
                    action == "delete" ? MessageBoxImage.Warning : MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes)
                return;
            change = proposal;
            dialog.DialogResult = true;
        }

        static StackPanel Row(StackPanel parent)
        {
            var row = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 7, 0, 5) };
            parent.Children.Add(row);
            return row;
        }

        static void AddButton(StackPanel row, string text, RoutedEventHandler click)
        {
            var button = new Button { Content = text, Margin = new Thickness(0, 0, 8, 0) };
            button.Click += click;
            row.Children.Add(button);
        }

        static string Value(ComboBox? box) => box is { SelectedIndex: > 0, SelectedItem: string value } ? value : "";

        static ComboBox Choices(StackPanel row, string label, string[] values)
        {
            var box = new ComboBox { Width = 126, ItemsSource = values.Prepend(label).ToArray(), SelectedIndex = 0, ToolTip = label, Margin = new Thickness(0, 0, 8, 0) };
            AutomationProperties.SetName(box, label);
            row.Children.Add(box);
            return box;
        }
    }
}
