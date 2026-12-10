using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private BitmapSource? originalPhoto;
    private DispatcherTimer? adjustDisplayTimer;
    private long displayRevision;
    private MouseButton? panButton;
    private Point panStart;
    private Vector panOffset;

    private void SetAnnotationPhoto(BitmapSource? photo)
    {
        photo?.Freeze();
        originalPhoto = photo;
        ImageSource.Source = photo;
        ScheduleDisplay();
    }

    private void AdjustDisplay(object sender, RoutedPropertyChangedEventArgs<double> e) => ScheduleDisplay();

    private void ResetDisplay(object sender, RoutedEventArgs e)
    {
        DisplayBrightness.Value = 0;
        DisplayContrast.Value = 0;
        OverlayOpacity.Value = 100;
        ShowOverlay.IsChecked = true;
    }

    private void ScheduleDisplay()
    {
        displayRevision++;
        adjustDisplayTimer?.Stop();
        if (originalPhoto is null)
            return;
        if (DisplayBrightness.Value == 0 && DisplayContrast.Value == 0)
        {
            ImageSource.Source = originalPhoto;
            return;
        }

        if (adjustDisplayTimer is null)
        {
            adjustDisplayTimer = new DispatcherTimer(DispatcherPriority.Background, Dispatcher)
            {
                Interval = TimeSpan.FromMilliseconds(100),
            };
            adjustDisplayTimer.Tick += ApplyDisplay;
        }
        adjustDisplayTimer.Start();
    }

    private async void ApplyDisplay(object? sender, EventArgs e)
    {
        adjustDisplayTimer?.Stop();
        if (originalPhoto is not { } photo)
            return;
        long revision = displayRevision;
        double brightness = DisplayBrightness.Value;
        double contrast = DisplayContrast.Value;
        BitmapSource adjusted;
        try
        {
            adjusted = await Task.Run(() => AdjustPhoto(photo, brightness, contrast));
        }
        catch (Exception error) when (error is ArgumentException or InvalidOperationException or OverflowException)
        {
            if (displayRevision == revision)
                Note.Text = "화면 밝기·대비를 적용할 수 없습니다.";
            return;
        }
        if (displayRevision == revision)
            ImageSource.Source = adjusted;
    }

    private static BitmapSource AdjustPhoto(BitmapSource photo, double brightness, double contrast)
    {
        var source = new FormatConvertedBitmap(photo, PixelFormats.Bgra32, null, 0);
        int stride = checked(source.PixelWidth * 4);
        byte[] pixels = new byte[checked(stride * source.PixelHeight)];
        source.CopyPixels(pixels, stride, 0);

        byte[] map = new byte[256];
        double gain = Math.Pow(3, contrast / 100);
        double offset = 128 + brightness * 2.55;
        for (int i = 0; i < map.Length; i++)
            map[i] = (byte)Math.Clamp(Math.Round((i - 128) * gain + offset), 0, 255);
        for (int i = 0; i < pixels.Length; i += 4)
        {
            pixels[i] = map[pixels[i]];
            pixels[i + 1] = map[pixels[i + 1]];
            pixels[i + 2] = map[pixels[i + 2]];
        }
        var adjusted = BitmapSource.Create(source.PixelWidth, source.PixelHeight, source.DpiX, source.DpiY,
            PixelFormats.Bgra32, null, pixels, stride);
        adjusted.Freeze();
        return adjusted;
    }

    private void BeginViewportPan(object sender, MouseButtonEventArgs e)
    {
        bool panning = e.ChangedButton == MouseButton.Middle ||
            e.ChangedButton == MouseButton.Left && (Keyboard.IsKeyDown(Key.Space) || ShortcutPanPressed());
        if (!panning || loadedImage is null || loading || stroking || IsDrawingBox ||
            !Viewport.CaptureMouse())
            return;
        panButton = e.ChangedButton;
        panStart = e.GetPosition(Viewport);
        panOffset = new(Viewport.HorizontalOffset, Viewport.VerticalOffset);
        Viewport.Cursor = Cursors.ScrollAll;
        e.Handled = true;
    }

    private void MoveViewportPan(object sender, MouseEventArgs e)
    {
        if (panButton is null)
            return;
        Vector travel = e.GetPosition(Viewport) - panStart;
        Viewport.ScrollToHorizontalOffset(panOffset.X - travel.X);
        Viewport.ScrollToVerticalOffset(panOffset.Y - travel.Y);
        e.Handled = true;
    }

    private void EndViewportPan(object sender, MouseButtonEventArgs e)
    {
        if (panButton != e.ChangedButton)
            return;
        Viewport.ReleaseMouseCapture();
        e.Handled = true;
    }

    private void ViewportCaptureLost(object sender, MouseEventArgs e)
    {
        if (panButton is null)
            return;
        panButton = null;
        Viewport.ClearValue(CursorProperty);
    }
}
