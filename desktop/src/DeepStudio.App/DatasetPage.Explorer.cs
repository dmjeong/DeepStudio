using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private DatasetImage? SingleFile => Files.SelectedItems.Count == 1 ? Files.SelectedItem as DatasetImage : null;

    private static DatasetImage ExplorerRow(JsonElement row, string split)
    {
        long? Number(string field) => row.TryGetProperty(field, out var value) && value.ValueKind == JsonValueKind.Number
            && value.TryGetInt64(out var number) ? number : null;
        DateTime? Local(string field) => Number(field) is long ms && ms is >= -62135596800000 and <= 253402300799999
            ? DateTimeOffset.FromUnixTimeMilliseconds(ms).LocalDateTime : null;
        return new(Text(row, "path"), Text(row, "name"), row.GetProperty("annotated").GetBoolean(),
            row.GetProperty("class_name").GetString(), IsReviewed(row))
        {
            SplitName = split switch { "train" => "Train", "val" => "Val", _ => "Test" },
            Size = Number("size"), Created = Local("created_ms"), Modified = Local("modified_ms"),
            Problem = row.TryGetProperty("error", out _),
            Regions = row.TryGetProperty("region_classes", out var labels)
                ? string.Join(", ", labels.EnumerateArray().Select(item => item.GetString())) : ""
        };
    }

    private string CurrentRegions()
    {
        var labels = Classes.Items.OfType<Label>();
        if (boxEditing is not null)
        {
            var ids = boxEditing.Rows.Select(row => row.ClassId).ToHashSet();
            return string.Join(", ", labels.Where(label => ids.Contains(label.Id)).Select(label => label.Name));
        }
        if (mask is null) return "";
        bool[] present = new bool[256];
        foreach (var id in mask.Pixels.Span) present[id] = true;
        return string.Join(", ", labels.Where(label => present[label.Id]).Select(label => label.Name));
    }

    private void BrowseSplit(object sender, RoutedEventArgs e)
    {
        if (!loading) Split.SelectedValue = sender == BrowseVal ? "val" : sender == BrowseTest ? "test" : "train";
        UpdateControls();
    }

    private void FilesChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!editorReady || !IsManaging) return;
        ImageName.Text = SingleFile is { } row ? Path.GetFileNameWithoutExtension(row.Path) : "";
        if (!loading) UpdateControls();
    }

    private void UpdateExplorer(bool ready)
    {
        RefreshFilePreview();
        LabelTab.IsEnabled = !loading;
        if (!IsManaging) return;
        int count = Files.SelectedItems.Count;
        string split = Split.SelectedValue as string ?? "train";
        BrowseTrain.IsChecked = split == "train";
        BrowseVal.IsChecked = split == "val";
        BrowseTest.IsChecked = split == "test";
        Files.IsEnabled = SplitBar.IsEnabled = !loading;
        SelectionSummary.Text = count > 0 ? $"{count:N0}개 선택" : "선택한 파일";
        ExplorerCount.Text = $"{ImageCount.Text}   ·   {count:N0}개 선택";
        ExplorerEmpty.Visibility = source.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        ExplorerEmpty.Text = loading ? "파일 목록을 읽고 있습니다." : loadedProject.Length == 0 ? "프로젝트를 먼저 여세요." :
            imageSearch.Length > 0 || annotationFilter != "all" ? "검색 조건과 일치하는 파일이 없습니다." : "이 분할에 이미지가 없습니다.\n이미지 또는 폴더를 가져오세요.";
        bool current = ready && !IsDirty && workspace?.ProjectPath == loadedProject && loadedSplit == split;
        bool editable = current && count > 0;
        bool anomaly = datasetTask == "anomaly";
        UpdateDatasetManagementControls(current);
        ShowInFolder.IsEnabled = !loading && SingleFile is not null;
        OpenLabelEditor.IsEnabled = !loading && SingleFile is not null;
        DeleteFiles.IsEnabled = editable;
        ImageName.IsEnabled = current && SingleFile is not null;
        MoveTrain.IsEnabled = editable && split != "train" && (!anomaly || Files.SelectedItems.Cast<DatasetImage>().All(f => f.ClassName == "good"));
        MoveValidation.IsEnabled = editable && split != "val" && !anomaly;
        MoveTest.IsEnabled = editable && split != "test";
        ChangeImageClassButton.IsEnabled = editable && (!anomaly || split == "test") &&
            ExplorerClass.Items.Count >= (SupportsLabels ? 2 : 1);
        ExplorerClass.IsEnabled = FromClass.IsEnabled = current && (!anomaly || split == "test");
        if (anomaly && split == "train" && ExplorerClass.Items.Count > 0) ExplorerClass.SelectedIndex = 0;
    }

    private void SelectAllFiles(object sender, RoutedEventArgs e) => Files.SelectAll();
    private void ClearFileSelection(object sender, RoutedEventArgs e) => Files.UnselectAll();

    private void RevealFile(object sender, RoutedEventArgs e)
    {
        if (SingleFile is not { } row || loading) return;
        try
        {
            if (!File.Exists(row.Path)) throw new FileNotFoundException("파일을 찾을 수 없습니다. 새로 고침을 눌러 주세요.");
            var start = new ProcessStartInfo(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows), "explorer.exe"));
            start.ArgumentList.Add("/select,");
            start.ArgumentList.Add(row.Path);
            using var explorer = Process.Start(start);
        }
        catch (Exception ex) { Note.Text = ex.Message; }
    }

    private void FilesKeyDown(object sender, KeyEventArgs e)
    {
        if (Keyboard.Modifiers != ModifierKeys.None || e.Key is not (Key.Enter or Key.Delete)) return;
        e.Handled = true;
        if (e.Key == Key.Delete) DeleteSelected(sender, e);
        else EditSelectedFile(sender, e);
    }

    private void OpenFileRow(object sender, MouseButtonEventArgs e)
    {
        if (e.ChangedButton != MouseButton.Left || Keyboard.Modifiers != ModifierKeys.None) return;
        e.Handled = true;
        EditSelectedFile(sender, e);
    }

    private void EditSelectedFile(object sender, RoutedEventArgs e)
    {
        if (SingleFile is null || loading) return;
        if (SupportsLabels) LabelTab.IsChecked = true;
        else RevealFile(sender, e);
    }

    private async Task OpenSelectedLabelAsync()
    {
        if (loading) return;
        var target = LastSelectedFile ?? Images.SelectedItem as DatasetImage ?? source.FirstOrDefault();
        if (target is not null && (target.Path != loadedImage?.Path || (mask is null && boxEditing is null)))
        {
            if (!CanLeaveImage())
            {
                ManageTab.IsChecked = true;
                return;
            }
            // Do not let the ListBox SelectionChanged handler issue a second mask_open request.
            loading = true;
            try { Images.SelectedItem = target; }
            finally { loading = false; }
            await ReadAnnotationAsync(target);
        }
        if (Images.SelectedItem is DatasetImage item) Images.ScrollIntoView(item);
        FocusLabelCanvas();
    }

    private async void ChangeImageClass(object sender, RoutedEventArgs e)
    {
        if (ChangeImageClassButton.IsEnabled)
            await ApplySelectionAsync("reclass", from: (FromClass.SelectedItem as Label)?.Name ?? "",
                to: (ExplorerClass.SelectedItem as Label)?.Name ?? "");
    }

    private async void MoveImage(object sender, RoutedEventArgs e)
    {
        if (sender is Button { IsEnabled: true, Tag: string target })
            await ApplySelectionAsync("move", target);
    }

    private async void DeleteSelected(object sender, RoutedEventArgs e)
    {
        if (DeleteFiles.IsEnabled) await ApplySelectionAsync("delete");
    }

    private async Task ApplySelectionAsync(string action, string target = "", string from = "", string to = "")
    {
        if (workspace is null || !IsManaging || IsDirty || loading || WorkspaceBusy()) return;
        string project = loadedProject, split = loadedSplit, digest = workspace.DatasetDigest;
        var selected = Files.SelectedItems.Cast<DatasetImage>().ToArray();
        BatchChange change;
        try { change = PrepareBatch(datasetTask, split, selected, action, target, from, to); }
        catch (InvalidDataException error) { Note.Text = error.Message; return; }
        if (action == "reclass" && IsImageClassTask)
            selected = selected.Where(f => f.ClassName != to).ToArray();
        string preview = string.Join("\n", selected.Take(5).Select(file => file.Name));
        if (selected.Length > 5) preview += $"\n외 {selected.Length - 5:N0}장";
        if (MessageBox.Show(Window.GetWindow(this),
                $"{change.Description}\n\n{preview}\n\n변경 전 파일은 프로젝트 상위의 .deep_studio_dataset_archive 폴더에 보존됩니다. 계속할까요?",
                "선택 파일 변경", MessageBoxButton.YesNo, action == "delete" ? MessageBoxImage.Warning : MessageBoxImage.Question,
                MessageBoxResult.No) != MessageBoxResult.Yes) return;
        if (workspace.ProjectPath != project || loadedProject != project || workspace.DatasetDigest != digest ||
            loadedSplit != split || !IsManaging || loading || WorkspaceBusy() || IsDirty)
        {
            Note.Text = "프로젝트나 편집 상태가 바뀌었습니다. 새로 고침 후 다시 선택하세요.";
            return;
        }
        await ApplyDatasetEditAsync(change.Edit, $"{change.Description} 완료");
    }
}
