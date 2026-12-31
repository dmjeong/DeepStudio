using System.Windows;
using System.Windows.Media;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private static readonly IReadOnlyDictionary<int, Brush> MaskSelectionColors = new Dictionary<int, Brush>
    {
        [-1] = Brushes.White
    };
    private MaskGridSeed? selectedComponent;
    private long selectedComponentRevision;
    private bool selectedComponentEditable;

    private void SelectMaskComponent(int x, int y)
    {
        if (mask is null)
            return;
        ClearMaskSelection();
        Canvas.Focus();
        int at = y * mask.Width + x;
        if (!IsMaskObjectHidden(at, mask.Pixels.Span[at]) && mask.GridSeed(x, y) is { } component)
        {
            selectedComponent = component;
            selectedComponentRevision = mask.EditRevision;
            selectedComponentEditable = mask.CanReplaceSeed(component);
            var bounds = component.Bounds;
            var outline = BoxLabel.Rectangle(-1, new((double)bounds.X / imageWidth, (double)bounds.Y / imageHeight),
                new((double)(bounds.X + bounds.Width) / imageWidth, (double)(bounds.Y + bounds.Height) / imageHeight));
            BoxOverlay.Show([outline], 0, null, -1, [], MaskSelectionColors);
        }
        SyncRegionRow();
        UpdateControls();
    }

    private void ClearMaskSelection()
    {
        if (selectedComponent is null)
            return;
        selectedComponent = null;
        SyncRegionRow();
        ShowBoxes();
    }

    private void UpdateMaskSelectionControls(bool ready)
    {
        if (MaskSelectionTools is null)
            return;
        MaskSelectionTools.Visibility = SelectMaskTool.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;
        if (selectedComponent is not null && mask?.EditRevision != selectedComponentRevision)
            ClearMaskSelection();
        DuplicateMaskButton.IsEnabled = ReclassifyMaskButton.IsEnabled = DeleteMaskButton.IsEnabled = ready && selectedComponent is not null && selectedComponentEditable;
        if (selectedComponent is { } component)
        {
            int area = component.Spans.Sum(span => span.Right - span.Left + 1);
            string name = Classes.Items.OfType<Label>().FirstOrDefault(label => label.Id == component.ClassId)?.Name ?? $"{component.ClassId}";
            MaskSelectionDescription.Text = $"{name} · {area:N0} px²" + (selectedComponentEditable ? "" : " · 잠긴 픽셀 포함");
        }
        else MaskSelectionDescription.Text = "마스크에서 연결된 불량을 클릭하세요.";
    }

    private void ReclassifyMaskComponent(object sender, RoutedEventArgs e)
    {
        if (ReclassifyMaskButton.IsEnabled && Classes.SelectedItem is Label label)
            ApplyMaskComponentClass(checked((byte)label.Id));
    }

    private void DeleteMaskComponent(object sender, RoutedEventArgs e)
    {
        if (DeleteMaskButton.IsEnabled)
            ApplyMaskComponentClass(0);
    }

    private void ApplyMaskComponentClass(byte classId)
    {
        if (mask is null || selectedComponent is not { } component || mask.EditRevision != selectedComponentRevision)
            return;
        if (mask.ReclassifyComponent(component, classId))
        {
            ClearMaskSelection();
            RenderChanges();
            UpdateControls();
            Note.Text = classId == 0 ? "선택한 연결 영역을 지웠습니다." : "선택한 연결 영역의 클래스를 바꿨습니다.";
        }
    }
}
