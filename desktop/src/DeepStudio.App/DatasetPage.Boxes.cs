using System.Collections.Immutable;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private sealed record ObjectRow(int Number, string Title);

    private BoxEditing? boxEditing;
    private int selectedBox = -1;
    private bool updatingBoxList;
    private bool boxDragging;
    private BoxPoint dragOrigin;
    private BoxPoint? resizeAnchor;
    private int draftClass;
    private int dragIndex = -1;
    private BoxLabel? boxDraft;
    private readonly List<BoxPoint> orientedClicks = [];
    private ImmutableArray<BoxPoint> boxGuides = [];
    private IReadOnlyDictionary<int, Brush> boxColors = new Dictionary<int, Brush>();
    private IReadOnlyDictionary<int, string> boxNames = new Dictionary<int, string>();

    private bool IsBoxTask => datasetTask is "detect" or "obb";
    private bool IsImageClassTask => datasetTask is "classify" or "anomaly";
    private bool IsDrawingBox => boxDragging || orientedClicks.Count != 0;

    private void ConfigureTools(string task)
    {
        datasetTask = task;
        EnsureCanvasShortcuts();
        MaskTools.Visibility = task == "segment" ? Visibility.Visible : Visibility.Collapsed;
        BoxTools.Visibility = IsBoxTask ? Visibility.Visible : Visibility.Collapsed;
        ImageClassTools.Visibility = IsImageClassTask ? Visibility.Visible : Visibility.Collapsed;
        bool isAnomaly = task == "anomaly";
        ValidationSplit.Visibility = ValidationTarget.Visibility = isAnomaly ? Visibility.Collapsed : Visibility.Visible;
        if (isAnomaly)
        {
            if (Split.SelectedValue as string == "val")
                Split.SelectedValue = "train";
            if (TargetSplit.SelectedValue as string == "val")
                TargetSplit.SelectedValue = "train";
        }
        ShowOverlay.Visibility = task == "segment" || IsBoxTask ? Visibility.Visible : Visibility.Collapsed;
        EditHistory.Visibility = SnapGuides.Visibility = ShowOverlay.Visibility;
        ShortcutSettingsButton.Visibility = ShowOverlay.Visibility;
        DatasetHeading.Text = task switch
        {
            "segment" => "분할 정답 편집",
            "detect" => "탐지 박스 편집",
            "obb" => "회전 박스 편집",
            "classify" => "분류 데이터셋",
            "anomaly" => "이상검출 데이터셋",
            _ => "데이터셋",
        };
        SetBoxInstructions();
    }

    private void LoadBoxes(JsonElement record)
    {
        var labels = record.GetProperty("annotations").EnumerateArray().Select(row =>
            new BoxLabel(row.GetProperty("class_id").GetInt32(),
                [.. row.GetProperty("coordinates").EnumerateArray().Select(value => value.GetDouble())]));
        boxEditing = new(labels);
        var classes = Classes.Items.OfType<Label>().ToArray();
        boxColors = classes.ToDictionary(label => label.Id, label => (Brush)label.Swatch);
        boxNames = classes.ToDictionary(label => label.Id, label => label.Name);
        selectedBox = -1;
        RedrawBoxes();
    }

    private void ClearBoxes()
    {
        boxEditing = null;
        selectedBox = -1;
        CancelBox();
        RedrawBoxes();
    }

    private void RedrawBoxes()
    {
        if (BoxList is null)
            return;
        var labels = boxEditing?.Rows ?? [];
        if (selectedBox >= labels.Length)
            selectedBox = -1;
        updatingBoxList = true;
        BoxList.ItemsSource = labels.Select((label, index) => new ObjectRow(
            index, $"{index + 1}. {boxNames.GetValueOrDefault(label.ClassId, $"클래스 {label.ClassId}")}")).ToArray();
        BoxList.SelectedIndex = selectedBox;
        updatingBoxList = false;
        ShowBoxes();
        UpdateControls();
    }

    private void ShowBoxes()
    {
        BoxOverlay?.Show(boxEditing?.Rows ?? [], selectedBox, boxDraft, dragIndex, boxGuides, boxColors);
    }

    private void UpdateBoxControls(bool ready)
    {
        bool selected = boxEditing is not null && selectedBox >= 0 && selectedBox < boxEditing.Rows.Length;
        DuplicateBoxButton.IsEnabled = DeleteBoxButton.IsEnabled = ready && selected;
        ChangeBoxClassButton.IsEnabled = ready && selected && Classes.SelectedItem is Label;
        BoxList.IsEnabled = ready;
    }

    private void SetImageClassLabel(DatasetImage image)
    {
        if (!IsImageClassTask)
            return;
        CurrentImageClass.Text = $"현재 클래스: {image.ClassName ?? "미지정"}";
        if (Classes.Items.OfType<Label>().FirstOrDefault(label => label.Name == image.ClassName) is { } selected)
            Classes.SelectedItem = selected;
    }

    private async void ChangeImageClass(object sender, RoutedEventArgs e)
    {
        if (workspace is null || loadedImage is null || !ChangeImageClassButton.IsEnabled || Classes.SelectedItem is not Label label)
            return;
        if (label.Name == loadedImage.ClassName)
        {
            Note.Text = "이미 선택한 클래스에 속합니다.";
            return;
        }
        await ApplyDatasetEditAsync(new
        {
            action = "reclass", split = loadedSplit, target_split = loadedSplit, class_name = label.Name,
            paths = new[] { loadedImage.Path },
        }, $"'{label.Name}' 클래스로 이동했습니다.");
    }

    private async void MoveImage(object sender, RoutedEventArgs e)
    {
        if (!MoveImageButton.IsEnabled || loadedImage is null || TargetSplit.SelectedValue is not string target)
            return;
        if (target == loadedSplit)
        {
            Note.Text = "현재와 다른 분할을 선택하세요.";
            return;
        }
        if (!CanLeaveImage())
            return;
        await ApplyDatasetEditAsync(new
        {
            action = "move", split = loadedSplit, target_split = target, paths = new[] { loadedImage.Path },
        }, "원본과 정답을 대상 분할로 이동했습니다.");
    }

    private async Task ApplyDatasetEditAsync(object edit, string? message = null)
    {
        if (workspace is null || loading || WorkspaceBusy())
            return;
        SetLoading(true);
        try
        {
            await workspace.EditDatasetAsync(edit);
        }
        catch (Exception error)
        {
            Note.Text = error.Message;
            return;
        }
        finally { SetLoading(false); }
        await ReadImagesAsync(false);
        if (message is not null)
            Note.Text = message;
    }

    private void BoxToolChanged(object sender, RoutedEventArgs e)
    {
        if (BoxInstructions is null)
            return;
        EndGridPick();
        CancelBox();
        SetBoxInstructions();
        if (loadedImage is not null && Canvas.IsVisible)
            Canvas.Focus();
    }

    private void SetBoxInstructions()
    {
        if (BoxInstructions is null)
            return;
        BoxInstructions.Text = EraseBoxTool?.IsChecked == true
            ? "클릭한 위치의 맨 위 박스를 삭제합니다. 빈 공간은 변경하지 않습니다."
            : SelectBoxTool.IsChecked == true
            ? "박스를 선택해 끌면 이동합니다. 탐지 박스는 모서리를 끌어 크기를 바꿉니다."
            : datasetTask == "obb"
                ? "첫 변의 양 끝, 반대편 점 순서로 세 번 클릭합니다."
                : "원본 위에서 드래그해 영역을 지정합니다.";
    }

    private BoxPoint Position(MouseEventArgs e)
    {
        var point = e.GetPosition(Canvas);
        return new BoxPoint(point.X / imageWidth, point.Y / imageHeight).Clamp();
    }

    private void BeginBox(MouseButtonEventArgs e)
    {
        if (boxEditing is null || loading || WorkspaceBusy() || imageWidth < 1 || imageHeight < 1)
            return;
        var point = Position(e);
        Canvas.Focus();
        if (EraseBoxTool.IsChecked == true)
            EraseBoxAt(point);
        else if (SelectBoxTool.IsChecked == true)
        {
            resizeAnchor = ResizeAnchor(point);
            if (resizeAnchor is null)
                selectedBox = boxEditing.HitTest(point);
            RedrawBoxes();
            if (selectedBox >= 0)
                StartBoxDrag(point, selectedBox, boxEditing.Rows[selectedBox].ClassId);
        }
        else if (Classes.SelectedItem is Label label)
        {
            point = SnapBoxPoint(point, -1);
            if (datasetTask == "obb")
                AddOrientedPoint(point, label.Id);
            else
                StartBoxDrag(point, -1, label.Id);
        }
        e.Handled = true;
    }

    private void EraseBoxAt(BoxPoint point)
    {
        if (boxEditing?.DeleteAt(point) == true)
        {
            selectedBox = -1;
            RedrawBoxes();
            Note.Text = "클릭한 박스를 삭제했습니다. 실행 취소로 복원할 수 있습니다.";
        }
        else Note.Text = "이 위치에 박스가 없습니다.";
    }

    private BoxPoint? ResizeAnchor(BoxPoint point)
    {
        if (datasetTask != "detect" || boxEditing is null || selectedBox < 0)
            return null;
        var corners = boxEditing.Rows[selectedBox].Corners;
        double threshold = 7 / Scale.ScaleX;
        for (int index = 0; index < corners.Length; index++)
        {
            var corner = corners[index];
            if (Math.Abs(corner.X - point.X) * imageWidth <= threshold &&
                Math.Abs(corner.Y - point.Y) * imageHeight <= threshold)
                return corners[(index + 2) % corners.Length];
        }
        return null;
    }

    private void StartBoxDrag(BoxPoint point, int index, int classId)
    {
        if (!Canvas.CaptureMouse())
            return;
        boxDragging = true;
        dragOrigin = point;
        dragIndex = index;
        draftClass = classId;
        UpdateControls();
    }

    private void AddOrientedPoint(BoxPoint point, int classId)
    {
        if (boxEditing is null)
            return;
        if (orientedClicks.Count == 0)
            draftClass = classId;
        if (orientedClicks.Count < 2)
        {
            if (orientedClicks.Count == 1 &&
                Math.Sqrt(Math.Pow((point.X - orientedClicks[0].X) * imageWidth, 2) +
                          Math.Pow((point.Y - orientedClicks[0].Y) * imageHeight, 2)) < 2)
            {
                Note.Text = "첫 변의 양 끝을 2픽셀 이상 떨어뜨려 선택하세요.";
                return;
            }
            orientedClicks.Add(point);
            boxGuides = [.. orientedClicks];
            Note.Text = orientedClicks.Count == 1 ? "첫 변의 다른 끝점을 선택하세요." : "박스의 반대편 점을 선택하세요.";
        }
        else
        {
            var completed = BoxLabel.Oriented(draftClass, orientedClicks[0], orientedClicks[1], point, imageWidth, imageHeight);
            if (completed is null)
            {
                Note.Text = "반대편 점은 첫 변과 떨어져야 하며, 네 꼭짓점이 원본 안에 있어야 합니다.";
                return;
            }
            selectedBox = boxEditing.Add(completed);
            CancelBox();
            RedrawBoxes();
            Note.Text = "회전 박스를 추가했습니다. 저장하면 정답 파일에 반영합니다.";
        }
        ShowBoxes();
        UpdateControls();
    }

    private void ContinueBox(MouseEventArgs e)
    {
        if (boxEditing is null || !IsDrawingBox)
            return;
        var point = SnapBoxPoint(Position(e), dragIndex);
        if (boxDragging)
        {
            boxDraft = dragIndex >= 0 && resizeAnchor is null
                ? boxEditing.Rows[dragIndex].Moved(dragOrigin, point)
                : BoxLabel.Rectangle(draftClass, resizeAnchor ?? dragOrigin, point);
        }
        else
        {
            boxDraft = orientedClicks.Count == 2
                ? BoxLabel.Oriented(draftClass, orientedClicks[0], orientedClicks[1], point, imageWidth, imageHeight)
                : null;
            boxGuides = [.. orientedClicks, point];
        }
        ShowBoxes();
    }

    private void EndBox(MouseButtonEventArgs e)
    {
        if (boxEditing is null || !boxDragging)
            return;
        ContinueBox(e);
        if (boxDraft is { } label && (label.Rotated || label.Coordinates[2] * imageWidth >= 2 && label.Coordinates[3] * imageHeight >= 2))
        {
            if (dragIndex >= 0)
                boxEditing.Replace(dragIndex, label);
            else
                selectedBox = boxEditing.Add(label);
        }
        CancelBox();
        RedrawBoxes();
        e.Handled = true;
    }

    private void CancelBoxDrag()
    {
        if (boxDragging)
            CancelBox();
    }

    private void CancelBox()
    {
        boxDragging = false;
        resizeAnchor = null;
        dragIndex = -1;
        boxDraft = null;
        orientedClicks.Clear();
        boxGuides = [];
        if (Canvas?.IsMouseCaptured == true && !stroking)
            Canvas.ReleaseMouseCapture();
        ShowBoxes();
        UpdateControls();
    }

    private void SelectObject(object sender, SelectionChangedEventArgs e)
    {
        if (updatingBoxList || BoxList.SelectedItem is not ObjectRow row)
            return;
        selectedBox = row.Number;
        SelectBoxTool.IsChecked = true;
        if (boxEditing is not null &&
            Classes.Items.OfType<Label>().FirstOrDefault(label => label.Id == boxEditing.Rows[selectedBox].ClassId) is { } selected)
            Classes.SelectedItem = selected;
        ShowBoxes();
        UpdateControls();
    }

    private void ChangeBoxClass(object sender, RoutedEventArgs e)
    {
        if (!ChangeBoxClassButton.IsEnabled || boxEditing is null || Classes.SelectedItem is not Label label)
            return;
        boxEditing.Replace(selectedBox, boxEditing.Rows[selectedBox] with { ClassId = label.Id });
        RedrawBoxes();
    }

    private void DeleteBox(object sender, RoutedEventArgs e)
    {
        if (!DeleteBoxButton.IsEnabled || boxEditing is null)
            return;
        boxEditing.Delete(selectedBox);
        selectedBox = -1;
        RedrawBoxes();
    }

    internal async Task VerifyBoxesAsync()
    {
        await ActivateAsync();
        var editing = boxEditing ?? throw new InvalidDataException(Note.Text);
        var tiny = datasetTask == "obb"
            ? BoxLabel.Oriented(0, new(.05, .05), new(.15, .05), new(.05, .15), imageWidth, imageHeight)
            : BoxLabel.Rectangle(0, new(.05, .05), new(.15, .15));
        selectedBox = editing.Add(tiny ?? throw new InvalidDataException("검증용 박스를 만들지 못했습니다."));
        RedrawBoxes();
        DuplicateSelected(this, new RoutedEventArgs());
        if (editing.Rows.Length != 2 || selectedBox != 1)
            throw new InvalidDataException("박스 복제 결과가 다릅니다.");
        EraseBoxTool.IsChecked = true;
        EraseBoxAt(new(.1, .1));
        if (editing.Rows.Length != 1 || editing.Rows[0] == tiny)
            throw new InvalidDataException("클릭 삭제 결과가 다릅니다.");
        for (int i = 0; i < 3; i++) Undo(this, new RoutedEventArgs());
        if (editing.IsDirty) throw new InvalidDataException("박스 편집 취소 실패");
        DrawBoxTool.IsChecked = true;
        var label = datasetTask == "obb"
            ? BoxLabel.Oriented(0, new(.2, .2), new(.65, .35), new(.25, .65), imageWidth, imageHeight)
            : BoxLabel.Rectangle(0, new(.2, .25), new(.65, .75));
        if (label is null)
            throw new InvalidDataException("검증용 박스를 만들지 못했습니다.");
        if (datasetTask == "obb")
        {
            AddOrientedPoint(new(.2, .2), 0);
            AddOrientedPoint(new(.65, .35), 0);
            if (SaveButton.IsEnabled || UndoButton.IsEnabled)
                throw new InvalidDataException("미완성 회전 박스를 저장하거나 되돌릴 수 없습니다.");
            AddOrientedPoint(new(.25, .65), 0);
        }
        else
        {
            selectedBox = editing.Add(label);
            RedrawBoxes();
        }
        if (!SaveButton.IsEnabled || !UndoButton.IsEnabled)
            throw new InvalidDataException("완성된 박스의 편집 버튼이 비활성화됐습니다.");
        Undo(this, new RoutedEventArgs());
        Redo(this, new RoutedEventArgs());
        var image = loadedImage ?? throw new InvalidDataException("선택한 영상이 없습니다.");
        await SaveAnnotationAsync();
        if (editing.IsDirty)
            throw new InvalidDataException(Note.Text);
        await ReadAnnotationAsync(image);
        if (boxEditing is null || boxEditing.Rows.Length != editing.Rows.Length ||
            boxEditing.Rows[^1].ClassId != label.ClassId ||
            boxEditing.Rows[^1].Coordinates.Zip(label.Coordinates).Any(pair => Math.Abs(pair.First - pair.Second) > 1e-7))
            throw new InvalidDataException("정답을 다시 열었을 때 박스 좌표가 일치하지 않습니다.");
    }
}
