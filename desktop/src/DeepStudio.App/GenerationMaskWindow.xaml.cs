using System.IO;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace DeepStudio.App;

public partial class GenerationMaskWindow : Window
{
    private sealed record MaskClass(int Id, string Name);
    private readonly MaskEditing document;
    private readonly WriteableBitmap overlay;
    private readonly uint[] colors = new uint[256];
    private double zoom = 1;
    private bool auto = true;
    private bool ending;

    internal GenerationMaskWindow(string image, int width, int height, byte[] indices, string[] names, int selected)
    {
        document = new(width, height, indices);
        overlay = new WriteableBitmap(width, height, 96, 96, PixelFormats.Pbgra32, null);
        InitializeComponent();
        var bitmap = ReadImage(image);
        if (bitmap.PixelWidth != width || bitmap.PixelHeight != height)
            throw new InvalidDataException("비교 이미지와 정답 마스크 크기가 다릅니다.");
        Picture.Source = bitmap;
        Mask.Source = overlay;
        var rows = names.Select((name, id) => new MaskClass(id, name)).Skip(1).ToArray();
        ClassBox.ItemsSource = rows;
        ClassBox.SelectedItem = rows.FirstOrDefault(item => item.Id == selected) ?? rows.FirstOrDefault();
        uint[] palette = [0x906090c0, 0x90a85030, 0x90489577, 0x906963af, 0x908d7350,
                          0x90a85975, 0x905e85b0, 0x90669b48];
        for (int i = 1; i < 255; i++)
        {
            uint color = palette[(i - 1) % palette.Length];
            colors[i] = 0x90000000 | (((color >> 16 & 255) * 0x90 / 255) << 16) |
                (((color >> 8 & 255) * 0x90 / 255) << 8) | ((color & 255) * 0x90 / 255);
        }
        colors[255] = 0x80474747;
        Render(new MaskRect(0, 0, width, height));
        Loaded += (_, _) => Fit();
    }

    internal ReadOnlyMemory<byte> Pixels => document.Pixels;

    internal object BinaryMask()
    {
        byte[] values = document.Pixels.ToArray();
        for (int index = 0; index < values.Length; index++)
            values[index] = values[index] == 0 ? (byte)0 : (byte)255;
        var mask = BitmapSource.Create(document.Width, document.Height, 96, 96, PixelFormats.Gray8, null,
                                       values, document.Width);
        var png = new PngBitmapEncoder();
        png.Frames.Add(BitmapFrame.Create(mask));
        using var output = new MemoryStream();
        png.Save(output);
        return new { png = Convert.ToBase64String(output.ToArray()) };
    }

    internal static BitmapImage ReadImage(string path)
    {
        using var stream = File.OpenRead(path);
        var bitmap = new BitmapImage();
        bitmap.BeginInit();
        bitmap.CacheOption = BitmapCacheOption.OnLoad;
        bitmap.StreamSource = stream;
        bitmap.EndInit();
        bitmap.Freeze();
        return bitmap;
    }

    private void Down(object sender, MouseButtonEventArgs e)
    {
        if (document.HasActiveStroke || !Paint.CaptureMouse())
            return;
        byte? id = Erase.IsChecked == true ? (byte)0
            : ClassBox.SelectedItem is MaskClass row ? checked((byte)row.Id) : null;
        if (id is null)
        {
            Paint.ReleaseMouseCapture();
            return;
        }
        var point = At(e.GetPosition(Paint));
        document.BeginStroke(point.X, point.Y, (int)Radius.Value, id.Value);
        RedrawDirty();
        e.Handled = true;
    }

    private void Move(object sender, MouseEventArgs e)
    {
        if (!document.HasActiveStroke || !Paint.IsMouseCaptured)
            return;
        var point = At(e.GetPosition(Paint));
        document.ContinueStroke(point.X, point.Y);
        RedrawDirty();
    }

    private void Up(object sender, MouseButtonEventArgs e)
    {
        if (!document.HasActiveStroke)
            return;
        ending = true;
        try
        {
            Move(sender, e);
            document.EndStroke();
            Paint.ReleaseMouseCapture();
        }
        finally { ending = false; }
        e.Handled = true;
    }

    private void CaptureLost(object sender, MouseEventArgs e)
    {
        if (ending || !document.HasActiveStroke)
            return;
        document.CancelStroke();
        RedrawDirty();
    }

    private (int X, int Y) At(Point point) => (
        Math.Clamp((int)(point.X / zoom), 0, document.Width - 1),
        Math.Clamp((int)(point.Y / zoom), 0, document.Height - 1));

    private void RedrawDirty()
    {
        if (document.DirtyRegion is MaskRect region)
            Render(region);
    }

    private void Render(MaskRect region)
    {
        var indices = document.Pixels.Span;
        var pixels = new uint[region.Width * region.Height];
        int target = 0;
        for (int y = region.Y; y < region.Y + region.Height; y++)
            for (int x = region.X; x < region.X + region.Width; x++)
                pixels[target++] = colors[indices[y * document.Width + x]];
        overlay.WritePixels(new Int32Rect(region.X, region.Y, region.Width, region.Height),
                            pixels, region.Width * sizeof(uint), 0);
    }

    private void ViewportChanged(object sender, SizeChangedEventArgs e)
    {
        if (auto && Paint is not null)
            Fit();
    }

    private void Fit()
    {
        if (Scroll.ViewportWidth > 0 && Scroll.ViewportHeight > 0)
            Adjust(Math.Min(Scroll.ViewportWidth / document.Width, Scroll.ViewportHeight / document.Height));
    }

    private void Adjust(double factor)
    {
        zoom = Math.Clamp(factor, .01, 16);
        Paint.Width = zoom * document.Width;
        Paint.Height = zoom * document.Height;
    }

    private void ZoomOut(object sender, RoutedEventArgs e) { auto = false; Adjust(zoom / 1.25); }
    private void ZoomIn(object sender, RoutedEventArgs e) { auto = false; Adjust(zoom * 1.25); }
    private void Wheel(object sender, MouseWheelEventArgs e)
    {
        if ((Keyboard.Modifiers & ModifierKeys.Control) == 0)
            return;
        auto = false;
        Adjust(e.Delta > 0 ? zoom * 1.25 : zoom / 1.25);
        e.Handled = true;
    }
    private void Undo(object sender, RoutedEventArgs e) { document.Undo(); RedrawDirty(); }
    private void Redo(object sender, RoutedEventArgs e) { document.Redo(); RedrawDirty(); }
    private void Accept(object sender, RoutedEventArgs e) => DialogResult = true;
}
