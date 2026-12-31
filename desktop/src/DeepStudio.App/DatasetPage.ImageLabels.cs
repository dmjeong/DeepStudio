using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private sealed record ObjectRow(int Number, string Title, string Detail, Brush Swatch, string Description,
        MaskRegion? Region = null);

    private MaskEditing? listedMask;
    private long listedRevision;
    private bool syncingRegion;
    private CancellationTokenSource? regionScan;
    private Task imageLabelsReady = Task.CompletedTask;

    private ObjectRow BoxRow(BoxLabel box, int number)
    {
        var corners = box.Corners;
        double Edge(int a, int b)
        {
            double x = (corners[b].X - corners[a].X) * imageWidth;
            double y = (corners[b].Y - corners[a].Y) * imageHeight;
            return Math.Sqrt(x * x + y * y);
        }
        string name = boxNames.GetValueOrDefault(box.ClassId, $"클래스 {box.ClassId}");
        string size = $"{Edge(0, 1):0}×{Edge(1, 2):0}";
        return new(number, $"{number + 1}. {name}", size, boxColors.GetValueOrDefault(box.ClassId, Brushes.Gray),
            $"{name} · {size} px · {(box.Rotated ? "회전 상자" : "탐지 상자")}");
    }

    private void ShowLabelCount(int count, string? message = null)
    {
        ImageLabelCount.Text = message is null ? $"{count:N0}개" : "";
        NoImageLabels.Text = message ?? "라벨 없음";
        NoImageLabels.Visibility = count == 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private void UpdateImageLabels(bool ready)
    {
        BoxList.Visibility = IsBoxTask ? Visibility.Visible : Visibility.Collapsed;
        RegionList.Visibility = IsBoxTask ? Visibility.Collapsed : Visibility.Visible;
        RegionList.IsEnabled = ready && regionScan is null;
        if (IsBoxTask || mask is null || !IsLabeling)
        {
            regionScan?.Cancel();
            listedMask = null;
            RegionList.ItemsSource = null;
            ShowLabelCount(IsBoxTask ? BoxList.Items.Count : 0);
            return;
        }
        if (mask.HasActiveStroke || (mask == listedMask && mask.EditRevision == listedRevision)) return;
        regionScan?.Cancel();
        listedMask = mask;
        listedRevision = mask.EditRevision;
        RegionList.ItemsSource = null;
        RegionList.IsEnabled = false;
        ShowLabelCount(0, "라벨 확인 중…");
        regionScan = new();
        imageLabelsReady = ReadRegionsAsync(mask, listedRevision, regionScan);
    }

    private async Task ReadRegionsAsync(MaskEditing editor, long version, CancellationTokenSource request)
    {
        var token = request.Token;
        try
        {
            await Task.Delay(70, token);
            if (editor != mask || editor.EditRevision != version) return;
            if (editor.HasActiveStroke)
            {
                listedMask = null; // Re-scan after commit or cancelled pointer capture.
                return;
            }
            var pixels = editor.Pixels.ToArray();
            var hidden = hiddenMaskBits;
            var baseline = maskDisplayBaseline;
            var regions = await Task.Run(() => editor.ListRegions(pixels, hidden, baseline, token), token);
            if (token.IsCancellationRequested || editor != mask || editor.EditRevision != version) return;
            var labels = Classes.Items.OfType<Label>().ToDictionary(label => label.Id);
            var rows = regions.Select((region, i) =>
            {
                var label = labels.GetValueOrDefault(region.ClassId);
                var name = label?.Name ?? $"클래스 {region.ClassId}";
                string state = region.VisiblePoint < 0 ? "숨김" : region.Locked ? "잠금" : "";
                string detail = state.Length > 0 ? state : $"{region.Area:N0} px²";
                var b = region.Bounds;
                return new ObjectRow(i, $"{i + 1}. {name}", detail, label?.Swatch ?? Brushes.Gray,
                    $"{name} · {region.Area:N0} px² · X {b.X}, Y {b.Y} · {b.Width}×{b.Height} px {state}", region);
            }).ToArray();
            RegionList.ItemsSource = rows;
            ShowLabelCount(rows.Length);
            SyncRegionRow();
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested) { }
        catch (Exception error)
        {
            if (!token.IsCancellationRequested)
            {
                ShowLabelCount(0, "라벨을 읽지 못했습니다.");
                Note.Text = error.Message;
            }
        }
        finally
        {
            if (regionScan == request)
            {
                regionScan = null;
                RegionList.IsEnabled = !loading && !WorkspaceBusy() && !stroking && polygonPoints.Count == 0;
            }
            request.Dispose();
        }
    }

    private void SelectRegionRow(object sender, SelectionChangedEventArgs e)
    {
        if (syncingRegion || mask is null || listedMask != mask || mask.EditRevision != listedRevision ||
            RegionList.SelectedItem is not ObjectRow { Region: { } region }) return;
        if (region.VisiblePoint < 0)
        {
            ClearMaskSelection();
            Note.Text = "숨긴 라벨입니다. 저장 객체에서 표시를 켜세요.";
            UpdateControls();
            return;
        }
        SelectMaskTool.IsChecked = true;
        if (Classes.Items.OfType<Label>().FirstOrDefault(label => label.Id == region.ClassId) is { } label)
            Classes.SelectedItem = label;
        SelectMaskComponent(region.VisiblePoint % mask.Width, region.VisiblePoint / mask.Width);
        if (!fitMode) CenterOn(new(region.Bounds.X + region.Bounds.Width / 2d, region.Bounds.Y + region.Bounds.Height / 2d));
    }

    private void SyncRegionRow()
    {
        if (RegionList is null) return;
        syncingRegion = true;
        try
        {
            int first = selectedComponent is null ? -1 : selectedComponent.Spans.Min(span => span.Row * imageWidth + span.Left);
            var row = first < 0 ? null : RegionList.Items.OfType<ObjectRow>().FirstOrDefault(item => item.Region?.First == first);
            RegionList.SelectedItem = row;
            if (row is not null) RegionList.ScrollIntoView(row);
        }
        finally { syncingRegion = false; }
    }
}
