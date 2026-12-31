using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace DeepStudio.App;

public partial class ReviewPage
{
    // Centers and detail bounds are in original image coordinates. A zoom of
    // one means one device pixel per source pixel, including workspace scaling.
    private Row? zoomRow;
    private int sourceWidth, sourceHeight, viewRegion, viewRevision;
    private double manualZoom, displayScale, pixelsPerDip;
    private Point center, panStart;
    private Size pane;
    private readonly DispatcherTimer detailTimer = new() { Interval = TimeSpan.FromMilliseconds(175) };
    private sealed record DetailRequest(Int32Rect Box, int Edge);
    private DetailRequest? wanted, displayed;
    private BitmapImage? detailOriginal, detailTruth;
    private bool detailBusy;

    private void InitializeComparison()
    {
        detailTimer.Tick += async (_, _) =>
        {
            detailTimer.Stop();
            await FetchDetailAsync();
        };
        // An ancestor LayoutTransform can change without resizing either pane.
        LayoutUpdated += (_, _) =>
        {
            if (!HasComparison || !SourceView.IsVisible) return;
            if (PaneSize() != pane || Math.Abs(DeviceScale() - pixelsPerDip) > .0001)
                DrawComparison();
        };
        SourceView.IsVisibleChanged += (_, _) =>
        {
            if (SourceView.IsVisible) DrawComparison();
            else detailTimer.Stop();
        };
    }

    private double DeviceScale()
    {
        double dpi = VisualTreeHelper.GetDpi(SourceView).DpiScaleX;
        if (PresentationSource.FromVisual(SourceView)?.RootVisual is not Visual root) return dpi;
        return dpi * SourceView.TransformToAncestor(root).TransformBounds(new Rect(0, 0, 1, 1)).Width;
    }

    private Size PaneSize() => new(Math.Min(SourceView.ActualWidth, ResultView.ActualWidth),
                                   Math.Min(SourceView.ActualHeight, ResultView.ActualHeight));

    private void ClearDetail()
    {
        detailTimer.Stop();
        wanted = displayed = null;
        SourceDetail.Source = ResultDetail.Source = detailOriginal = detailTruth = null;
    }

    private void ClearComparison()
    {
        ClearDetail();
        if (SourceView.IsMouseCaptured) SourceView.ReleaseMouseCapture();
        if (ResultView.IsMouseCaptured) ResultView.ReleaseMouseCapture();
        SourceSize.Text = ZoomReadout.Text = "";
        ZoomTools.IsEnabled = false;
        sourceWidth = sourceHeight = 0;
    }

    private void SetComparison(Row row, int regionId, JsonElement reply)
    {
        ClearDetail();
        if (originalImage is null || Result.Source is null) return;
        sourceWidth = (int?)Number(reply, "source_width") ?? originalImage.PixelWidth;
        sourceHeight = (int?)Number(reply, "source_height") ?? originalImage.PixelHeight;
        if (!ReferenceEquals(zoomRow, row))
        {
            manualZoom = 0;
            zoomRow = row;
        }
        viewRevision = imageRevision;
        viewRegion = regionId;
        ZoomTools.IsEnabled = true;
        DrawComparison();
    }

    private void DrawComparison()
    {
        if (!HasComparison || sourceWidth <= 0 || sourceHeight <= 0) return;
        pane = PaneSize();
        pixelsPerDip = DeviceScale();
        if (pane.Width <= 0 || pane.Height <= 0 || pixelsPerDip <= 0) return;
        double fit = Math.Min(pane.Width / sourceWidth, pane.Height / sourceHeight);
        displayScale = manualZoom == 0 ? fit : manualZoom / pixelsPerDip;
        double halfWidth = pane.Width / (2 * displayScale), halfHeight = pane.Height / (2 * displayScale);
        static double Clamp(double value, double half, int limit) =>
            half * 2 >= limit - .0001 ? limit / 2d : Math.Clamp(value, half, limit - half);
        center = new(Clamp(center.X, halfWidth, sourceWidth), Clamp(center.Y, halfHeight, sourceHeight));
        double zoom = displayScale * pixelsPerDip;
        ZoomReadout.Text = $"{zoom * 100:0.#}%";
        ZoomReadout.ToolTip = "원본 1픽셀을 기준으로 한 화면 배율";
        SourceView.Cursor = ResultView.Cursor = displayScale > fit ? Cursors.Hand : Cursors.Arrow;

        void Place(Image layer, Int32Rect box)
        {
            if (layer.Source is not BitmapSource bitmap) return;
            layer.Width = box.Width * displayScale;
            layer.Height = box.Height * displayScale;
            Canvas.SetLeft(layer, Math.Round(((box.X - center.X) * displayScale + pane.Width / 2) * pixelsPerDip) / pixelsPerDip);
            Canvas.SetTop(layer, Math.Round(((box.Y - center.Y) * displayScale + pane.Height / 2) * pixelsPerDip) / pixelsPerDip);
            bool native = bitmap.PixelWidth == box.Width && bitmap.PixelHeight == box.Height;
            RenderOptions.SetBitmapScalingMode(layer, native && zoom >= 1
                ? BitmapScalingMode.NearestNeighbor : BitmapScalingMode.HighQuality);
        }

        var full = new Int32Rect(0, 0, sourceWidth, sourceHeight);
        Place(Original, full);
        Place(Result, full);
        if (displayed is not null)
        {
            Place(SourceDetail, displayed.Box);
            Place(ResultDetail, displayed.Box);
        }

        detailTimer.Stop();
        wanted = null;
        SourceSize.Text = $"{sourceWidth} × {sourceHeight}";
        if (originalImage is null || originalImage.PixelWidth == sourceWidth && originalImage.PixelHeight == sourceHeight ||
            Math.Max(sourceWidth, sourceHeight) * zoom <= Math.Max(originalImage.PixelWidth, originalImage.PixelHeight))
        {
            ClearDetail();
            return;
        }

        int left = Math.Max(0, (int)Math.Floor(center.X - halfWidth));
        int top = Math.Max(0, (int)Math.Floor(center.Y - halfHeight));
        int right = Math.Min(sourceWidth, (int)Math.Ceiling(center.X + halfWidth));
        int bottom = Math.Min(sourceHeight, (int)Math.Ceiling(center.Y + halfHeight));
        var box = new Int32Rect(left, top, right - left, bottom - top);
        int edge = Math.Min(4096, (int)Math.Ceiling(Math.Max(box.Width, box.Height) * Math.Min(1, zoom * 1.25)));
        wanted = new(box, edge);
        if (wanted == displayed)
        {
            if (detailOriginal is not null && (detailOriginal.PixelWidth + 1 < box.Width * Math.Min(1, zoom) ||
                detailOriginal.PixelHeight + 1 < box.Height * Math.Min(1, zoom)))
            {
                SourceSize.Text += " · 축소 표시";
                ZoomReadout.Text = $"≈{zoom * 100:0}%";
                ZoomReadout.ToolTip = "한 번에 표시할 수 있는 픽셀 수를 초과했습니다. 더 확대하면 원본 픽셀을 볼 수 있습니다.";
            }
            return;
        }
        SourceSize.Text += " · 확대 중";
        if (!detailBusy && SourceView.IsVisible) detailTimer.Start();
    }

    // Keep the overview while panning. At most one detail pair can be in flight.
    private async Task FetchDetailAsync()
    {
        var request = wanted;
        int revision = viewRevision;
        if (detailBusy || request is null || request == displayed || revision != imageRevision ||
            workspace is null || Rows.SelectedItem is not Row row || !ReferenceEquals(row, zoomRow)) return;
        detailBusy = true;
        bool Current() => revision == imageRevision && ReferenceEquals(row, Rows.SelectedItem) && request == wanted;
        try
        {
            var b = request.Box;
            int[] bounds = [b.X, b.Y, b.X + b.Width, b.Y + b.Height];
            var reply = await workspace.RequestAsync("inference_image", ImageQuery(row, viewRegion, bounds, request.Edge));
            if (!Current()) return;
            if (Number(reply, "index") != row.Index || !reply.TryGetProperty("detail_box", out var crop) ||
                crop.ValueKind != JsonValueKind.Array || !crop.EnumerateArray().Select(v => v.GetInt32()).SequenceEqual(bounds))
                throw new InvalidDataException("저장된 확대 영역을 확인할 수 없습니다.");
            var pair = await Task.Run(() => (Original: Decode(reply, "original_png"),
                Result: Decode(reply, "result_png"), Truth: Decode(reply, "ground_truth_png")));
            if (!Current()) return;
            if (pair.Original is null || pair.Result is null || truthImage is not null && pair.Truth is null)
                throw new InvalidDataException("저장된 확대 이미지가 없습니다.");
            displayed = request;
            detailOriginal = pair.Original;
            detailTruth = pair.Truth;
            ResultDetail.Source = pair.Result;
            RefreshSource();
            DrawComparison();
        }
        catch (Exception ex)
        {
            if (Current())
            {
                SourceSize.Text = "미리보기";
                Note.Text = $"확대 영역을 불러오지 못했습니다. {ex.Message}";
            }
        }
        finally
        {
            detailBusy = false;
            if (!Current() && wanted is not null && wanted != displayed && SourceView.IsVisible)
                detailTimer.Start();
        }
    }

    private void ZoomTo(double zoom, Point? cursor = null)
    {
        if (!HasComparison || displayScale <= 0 || pixelsPerDip <= 0) return;
        double fit = pixelsPerDip * Math.Min(pane.Width / sourceWidth, pane.Height / sourceHeight);
        manualZoom = Math.Clamp(zoom, Math.Min(1, fit), Math.Max(64, fit * 2));
        if (cursor is Point p)
            center += new Vector(p.X - pane.Width / 2, p.Y - pane.Height / 2) * (1 / displayScale - pixelsPerDip / manualZoom);
        DrawComparison();
    }

    private void ZoomIn(object sender, RoutedEventArgs e) => ZoomTo(displayScale * pixelsPerDip * 1.25);
    private void ZoomOut(object sender, RoutedEventArgs e) => ZoomTo(displayScale * pixelsPerDip * .8);
    private void ActualSize(object sender, RoutedEventArgs e) => ZoomTo(1);
    private void Fit(object sender, RoutedEventArgs e)
    {
        manualZoom = 0;
        DrawComparison();
    }
    private void ZoomWithWheel(object sender, MouseWheelEventArgs e)
    {
        if (!HasComparison) return;
        ZoomTo(displayScale * pixelsPerDip * (e.Delta > 0 ? 1.25 : .8), e.GetPosition((Canvas)sender));
        e.Handled = true;
    }

    private void BeginPan(object sender, MouseButtonEventArgs e)
    {
        if (!HasComparison || sender is not Canvas view) return;
        if (e.ClickCount == 2) Fit(sender, e);
        else if (view.Cursor == Cursors.Hand && view.CaptureMouse())
        {
            panStart = e.GetPosition(view);
            view.Cursor = Cursors.SizeAll;
        }
        e.Handled = true;
    }

    private void MovePan(object sender, MouseEventArgs e)
    {
        if (sender is not Canvas { IsMouseCaptured: true } view || displayScale <= 0) return;
        var point = e.GetPosition(view);
        PanBy(point - panStart);
        panStart = point;
        view.Cursor = Cursors.SizeAll;
        e.Handled = true;
    }

    private void PanBy(Vector movement)
    {
        center -= movement / displayScale;
        DrawComparison();
    }

    private void EndPan(object sender, MouseButtonEventArgs e) => ((Canvas)sender).ReleaseMouseCapture();
    private void PanLost(object sender, MouseEventArgs e) => DrawComparison();

    internal void VerifyComparisonZoom(bool restoreFit = true)
    {
        UpdateLayout();
        DrawComparison();
        if (!HasComparison || !SourceView.IsVisible || pane.Width <= 0 || pane.Height <= 0 ||
            PresentationSource.FromVisual(SourceView)?.RootVisual is not Visual root)
            throw new InvalidDataException("두 비교 화면의 표시 영역이 비어 있습니다.");
        ZoomTo(1);
        UpdateLayout();
        double deviceWidth = Original.TransformToAncestor(root).TransformBounds(new Rect(Original.RenderSize)).Width *
                             VisualTreeHelper.GetDpi(Original).DpiScaleX;
        if (Math.Abs(deviceWidth - sourceWidth) > 1 || Original.Width != Result.Width ||
            Canvas.GetLeft(Original) != Canvas.GetLeft(Result) || Canvas.GetTop(Original) != Canvas.GetTop(Result))
            throw new InvalidDataException($"원본과 결과의 1:1 좌표가 일치하지 않습니다. {deviceWidth:F1} / {sourceWidth}");
        double fit = pixelsPerDip * Math.Min(pane.Width / sourceWidth, pane.Height / sourceHeight);
        ZoomTo(Math.Max(2, fit * 2), new Point(pane.Width / 3, pane.Height / 3));
        var before = center;
        PanBy(new Vector(-8, -8));
        if (center == before || Original.Width != Result.Width || Canvas.GetLeft(Original) != Canvas.GetLeft(Result) ||
            Canvas.GetTop(Original) != Canvas.GetTop(Result))
            throw new InvalidDataException("원본과 결과의 확대 위치가 다릅니다.");
        if (restoreFit)
        {
            manualZoom = 0;
            DrawComparison();
            UpdateLayout();
            if (fit >= 1 && originalImage?.PixelWidth == sourceWidth && originalImage.PixelHeight == sourceHeight &&
                (RenderOptions.GetBitmapScalingMode(Original) != BitmapScalingMode.NearestNeighbor ||
                 RenderOptions.GetBitmapScalingMode(Result) != BitmapScalingMode.NearestNeighbor))
                throw new InvalidDataException("원본 픽셀 확대에 보간이 적용되었습니다.");
        }
    }
}
