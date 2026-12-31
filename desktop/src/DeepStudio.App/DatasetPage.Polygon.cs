using System.Collections.Immutable;
using System.Windows;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private readonly List<MaskPoint> polygonPoints = [];
    private byte polygonClass;

    private MaskPoint MaskPolygonPoint(Point point) =>
        new(Math.Clamp(point.X, 0, imageWidth), Math.Clamp(point.Y, 0, imageHeight));

    private void AddPolygonPoint(Point point, int clicks)
    {
        if (mask is null || Classes.SelectedItem is not Label label)
            return;
        if (polygonPoints.Count >= 4096)
        {
            FinishPolygon();
            return;
        }
        if (polygonPoints.Count > 0 && clicks > 1)
        {
            FinishPolygon();
            return;
        }
        if (polygonPoints.Count == 0)
            polygonClass = checked((byte)label.Id);
        var vertex = MaskPolygonPoint(point);
        if (polygonPoints.Count == 0 || polygonPoints[^1] != vertex)
            polygonPoints.Add(vertex);
        PreviewPolygon(null);
        Canvas.Focus();
        UpdateControls();
        Note.Text = polygonPoints.Count < 3 ? "원본에서 다각형 꼭짓점을 추가하세요." :
            "Enter 또는 더블클릭으로 영역을 채웁니다. Esc로 취소할 수 있습니다.";
    }

    private void PreviewPolygon(Point? cursor)
    {
        if (imageWidth <= 0 || imageHeight <= 0)
            return;
        var points = polygonPoints.Select(point => new BoxPoint(point.X / imageWidth, point.Y / imageHeight));
        if (cursor is Point tip)
        {
            var vertex = MaskPolygonPoint(tip);
            points = points.Append(new(vertex.X / imageWidth, vertex.Y / imageHeight));
        }
        ImmutableArray<BoxPoint> guides = [.. points];
        BoxOverlay.Show([], -1, null, -1, guides, boxColors);
    }

    private void FinishPolygon()
    {
        if (polygonPoints.Count < 3 || mask is null || loading || WorkspaceBusy())
            return;
        bool changed = mask.FillPolygon(polygonPoints, polygonClass);
        ClearPolygon();
        if (changed)
            RenderChanges();
        UpdateControls();
        Note.Text = changed ? "다각형을 추가했습니다. 저장하면 정답에 반영됩니다." :
            "새로 색칠할 픽셀이 없습니다.";
    }

    private void ClosePolygon(object sender, RoutedEventArgs e) => FinishPolygon();

    private void MaskToolChanged(object sender, RoutedEventArgs e)
    {
        if (!editorReady) return;
        FinishRectangle(null);
        EndGridPick();
        if (polygonPoints.Count > 0 && PolygonTool?.IsChecked != true)
            ClearPolygon();
        if (SelectMaskTool?.IsChecked != true)
            ClearMaskSelection();
        if (MaskSelectionTools is not null)
            UpdateControls();
        if (loadedImage is not null && Canvas.IsVisible)
            Canvas.Focus();
    }

    private void ClearPolygon()
    {
        polygonPoints.Clear();
        if (BoxOverlay is not null)
            ShowBoxes();
    }
}
