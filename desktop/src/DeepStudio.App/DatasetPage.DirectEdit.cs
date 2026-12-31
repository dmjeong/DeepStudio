using System.Windows;

namespace DeepStudio.App;

public partial class DatasetPage
{
    // Only the outline changes during a drag. The mouse-up commits a single edit.
    private (int X, int Y, byte ClassId)? rectangleStart;

    private void StartRectangle(Point point, byte classId)
    {
        rectangleStart = ((int)point.X, (int)point.Y, classId);
        stroking = true;
        UpdateControls();
        PreviewRectangle(point);
    }

    private void PreviewRectangle(Point point)
    {
        if (rectangleStart is not { } first) return;
        int x = Math.Clamp((int)point.X, 0, imageWidth - 1);
        int y = Math.Clamp((int)point.Y, 0, imageHeight - 1);
        var outline = BoxLabel.Rectangle(-1,
            new((double)Math.Min(first.X, x) / imageWidth, (double)Math.Min(first.Y, y) / imageHeight),
            new((Math.Max(first.X, x) + 1d) / imageWidth, (Math.Max(first.Y, y) + 1d) / imageHeight));
        BoxOverlay.Show([], -1, outline, -1, [], MaskSelectionColors);
    }

    private void FinishRectangle(Point? end)
    {
        if (rectangleStart is not { } first) return;
        rectangleStart = null;
        stroking = false;
        if (Canvas.IsMouseCaptured) Canvas.ReleaseMouseCapture();
        ShowBoxes();
        if (end is Point corner && mask is not null && !loading && !WorkspaceBusy())
        {
            bool changed = mask.FillRectangle(first.X, first.Y, (int)corner.X, (int)corner.Y, first.ClassId);
            if (changed) RenderChanges();
            Note.Text = changed ? "배경에 사각형을 추가했습니다. 기존 라벨과 잠금 영역은 유지됩니다." :
                "선택한 영역에 편집 가능한 배경이 없습니다.";
        }
        else Note.Text = "사각형 그리기를 취소했습니다.";
        UpdateControls();
    }

    private void DuplicateSelected(object sender, RoutedEventArgs e)
    {
        if (loading || WorkspaceBusy() || stroking || IsDrawingBox || polygonPoints.Count > 0) return;
        EndGridPick();
        if (IsBoxTask && DuplicateBoxButton.IsEnabled && boxEditing is not null)
        {
            int copy = boxEditing.Duplicate(selectedBox, imageWidth, imageHeight);
            if (copy < 0) Note.Text = "주변에 겹치지 않는 복제 위치가 없습니다.";
            else
            {
                selectedBox = copy;
                SelectBoxTool.IsChecked = true;
                RedrawBoxes();
                Note.Text = "복제한 박스를 선택했습니다. 드래그해서 위치를 조정하세요.";
            }
        }
        else if (DuplicateMaskButton.IsEnabled && mask is not null &&
                 selectedComponent is { } seed && selectedComponentRevision == mask.EditRevision)
        {
            if (mask.Duplicate(seed) is { } span)
            {
                RenderChanges();
                SelectMaskComponent(span.Left, span.Row);
                Note.Text = "연결 영역을 빈 공간에 복제했습니다.";
            }
            else Note.Text = "주변에 기존 라벨과 분리된 복제 위치가 없습니다.";
        }
        else Note.Text = "복제할 영역을 선택하세요. 잠긴 마스크는 복제할 수 없습니다.";
        Canvas.Focus();
    }
}
