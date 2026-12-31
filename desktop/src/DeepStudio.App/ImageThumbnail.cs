using System.IO;
using System.Windows.Media.Imaging;

namespace DeepStudio.App;

/// <summary>Decode off the UI thread without holding an image file open during dataset moves.</summary>
internal sealed record ImageThumbnail(BitmapSource Image, int Width, int Height)
{
    internal static ImageThumbnail Read(string path, int maximumSide)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        var frame = BitmapFrame.Create(stream, BitmapCreateOptions.DelayCreation, BitmapCacheOption.None);
        int width = frame.PixelWidth, height = frame.PixelHeight;
        stream.Position = 0;
        var image = new BitmapImage();
        image.BeginInit();
        image.CacheOption = BitmapCacheOption.OnLoad;
        if (Math.Max(width, height) > maximumSide)
        {
            if (width >= height) image.DecodePixelWidth = maximumSide;
            else image.DecodePixelHeight = maximumSide;
        }
        image.StreamSource = stream;
        image.EndInit();
        image.Freeze();
        return new(image, width, height);
    }
}
