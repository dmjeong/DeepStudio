using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class CenterCropWindow : Window
{
    private sealed record Original(int Width, int Height, BitmapSource Image);
    private Original? original;
    private CenterCropManifest? crop;
    private int previewRevision;

    internal CenterCropWindow()
    {
        InitializeComponent();
        Closed += (_, _) => ++previewRevision;
    }

    internal string SavedPath { get; private set; } = "";
    internal CenterCropManifest? SavedCrop { get; private set; }

    private async void ChooseImage(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog { Filter = "이미지|*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff" };
        if (picker.ShowDialog(this) != true)
            return;
        string path = picker.FileName;
        int revision = ++previewRevision;
        original = null;
        crop = null;
        Source.Source = null;
        FileName.Text = path;
        Dimensions.Text = "";
        UpdateOverlay();
        Notice.Text = "기준 이미지를 읽고 있습니다.";
        try
        {
            var image = await Task.Run(() => Decode(path));
            if (revision != previewRevision)
                return;
            original = image;
            Source.Source = image.Image;
            Dimensions.Text = $"원본 {image.Width:N0}×{image.Height:N0} px";
            if (CropWidth.Text.Length == 0)
                CropWidth.Text = Math.Min(image.Width, 65536).ToString(CultureInfo.InvariantCulture);
            if (CropHeight.Text.Length == 0)
                CropHeight.Text = Math.Min(image.Height, 65536).ToString(CultureInfo.InvariantCulture);
            UpdateOverlay();
        }
        catch (Exception error)
        {
            if (revision == previewRevision)
                Notice.Text = error.Message;
        }
    }

    private static Original Decode(string path)
    {
        using var source = File.OpenRead(path);
        var decoder = BitmapDecoder.Create(source, BitmapCreateOptions.DelayCreation, BitmapCacheOption.OnDemand);
        var frame = decoder.Frames[0];
        int width = frame.PixelWidth, height = frame.PixelHeight;
        if (width <= 0 || height <= 0)
            throw new InvalidDataException("원본 이미지 크기를 읽을 수 없습니다.");

        // Use full source dimensions for the ROI math and a bounded bitmap for display.
        using var pixels = File.OpenRead(path);
        var preview = new BitmapImage();
        preview.BeginInit();
        preview.CacheOption = BitmapCacheOption.OnLoad;
        preview.StreamSource = pixels;
        if (width >= height && width > 1800)
            preview.DecodePixelWidth = 1800;
        else if (height > 1800)
            preview.DecodePixelHeight = 1800;
        preview.EndInit();
        preview.Freeze();
        return new(width, height, preview);
    }

    private void Redraw(object sender, RoutedEventArgs e) => UpdateOverlay();

    private void UpdateOverlay()
    {
        if (SaveCrop is null || Outline is null || Shade is null)
            return;
        crop = null;
        SaveCrop.IsEnabled = false;
        Outline.Visibility = Visibility.Collapsed;
        Shade.Data = null;
        if (original is null)
            return;

        double scale = Math.Min(Preview.ActualWidth / original.Width, Preview.ActualHeight / original.Height);
        Source.Width = original.Width * scale;
        Source.Height = original.Height * scale;
        double x = (Preview.ActualWidth - Source.Width) / 2;
        double y = (Preview.ActualHeight - Source.Height) / 2;
        var frame = new Rect(x, y, Source.Width, Source.Height);

        try { crop = CenterCropManifest.Parse(CropWidth.Text, CropHeight.Text, original.Width, original.Height); }
        catch (ArgumentException error) { Notice.Text = error.Message; return; }

        var (left, top) = crop.TopLeft(original.Width, original.Height);
        var area = new Rect(x + left * scale, y + top * scale, crop.Width * scale, crop.Height * scale);
        Shade.Data = new CombinedGeometry(GeometryCombineMode.Exclude, new RectangleGeometry(frame), new RectangleGeometry(area));
        Canvas.SetLeft(Outline, area.Left);
        Canvas.SetTop(Outline, area.Top);
        Outline.Width = area.Width;
        Outline.Height = area.Height;
        Outline.Visibility = Visibility.Visible;
        Notice.Text = $"원본 좌표 X {left:N0} · Y {top:N0} · 너비 {crop.Width:N0} · 높이 {crop.Height:N0}";
        SaveCrop.IsEnabled = true;
    }

    private void Save(object sender, RoutedEventArgs e)
    {
        if (crop is not CenterCropManifest selected)
            return;
        var picker = new SaveFileDialog { Filter = "중앙 ROI 설정 (*.json)|*.json", FileName = "center_crop.json",
            AddExtension = true, DefaultExt = ".json", OverwritePrompt = true };
        if (picker.ShowDialog(this) != true)
            return;
        try
        {
            selected.Save(picker.FileName);
            SavedPath = picker.FileName;
            SavedCrop = selected;
            DialogResult = true;
        }
        catch (Exception error) { Notice.Text = error.Message; }
    }
}
