using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace DeepStudio.App;

internal enum SmokePage { Project, Dataset, Training, Inference, Export, Generation, Models, Vlm }

public partial class MainWindow
{
    private const int CaptureWidth = 1440, CaptureHeight = 900;
    private string? captureDirectory;
    private bool capturingSmokePage;

    internal void PrepareSmokeCaptures()
    {
        var path = Environment.GetEnvironmentVariable("DEEPSTUDIO_SMOKE_SCREENSHOTS");
        if (!smokeTest || string.IsNullOrWhiteSpace(path))
            return;

        captureDirectory = Directory.CreateDirectory(path).FullName;
        // The CI runner may have no Korean system font. Keep the fallback private to this window.
        string fonts = Path.Combine(captureDirectory, "fonts");
        if (Directory.Exists(fonts))
        {
            var folder = new Uri(fonts + Path.DirectorySeparatorChar);
            var korean = new Typeface(new FontFamily(folder, "./#NanumGothic"), FontStyles.Normal,
                FontWeights.Normal, FontStretches.Normal);
            if (!korean.TryGetGlyphTypeface(out var face) || !face.CharacterToGlyphMap.ContainsKey('한'))
                throw new InvalidDataException("The WPF screenshot font is missing Hangul glyphs.");
            FontFamily = new FontFamily(folder, $"{FontFamily.Source}, ./#NanumGothic");
            Resources[SystemFonts.MessageFontFamilyKey] = FontFamily;
        }

        // Use a fixed client area, independent of the runner's title bar and desktop resolution.
        WindowStyle = WindowStyle.None;
        ResizeMode = ResizeMode.NoResize;
        Width = CaptureWidth;
        Height = CaptureHeight;
    }

    internal async Task CaptureSmokePageAsync(SmokePage page)
    {
        if (captureDirectory is null)
            return;

        // Other pages have already been populated by the E2E assertions. Do not start another
        // asynchronous refresh from SelectionChanged while capturing or restoring the selection.
        if (page == SmokePage.Generation)
            await Generation.ActivateAsync();
        int previous = Navigation.SelectedIndex;
        capturingSmokePage = true;
        try
        {
            Navigation.SelectedIndex = (int)page;
            await Dispatcher.Yield(DispatcherPriority.ContextIdle);
            var root = (FrameworkElement)Content;
            var size = new Size(CaptureWidth, CaptureHeight);
            void ArrangeClient(Size client)
            {
                root.Measure(client);
                root.Arrange(new Rect(client));
                root.UpdateLayout();
            }
            ArrangeClient(size);

            void Save()
            {
                var bitmap = new RenderTargetBitmap(CaptureWidth, CaptureHeight, 96, 96, PixelFormats.Pbgra32);
                bitmap.Render(root);
                var encoder = new PngBitmapEncoder();
                encoder.Frames.Add(BitmapFrame.Create(bitmap));
                string name = $"{(int)page + 1:00}-{page.ToString().ToLowerInvariant()}.png";
                using var output = File.Create(Path.Combine(captureDirectory, name));
                encoder.Save(output);
            }

            if (page == SmokePage.Dataset)
                Dataset.CaptureSmokeMask(Save);
            else
                Save();

            // Save first so a layout regression still leaves a diagnostic artifact.
            CheckNavigation(root);
            if (page == SmokePage.Training)
                CheckVisible(Dashboard.BestMetricCards, TrainPage);
            if (page == SmokePage.Inference)
            {
                CheckVisible(Review.Original, Review);
                CheckVisible(Review.Result, Review);
            }
            if (page == SmokePage.Vlm)
            {
                CheckVisible(VlmReview.Preview, VlmReview);
                try
                {
                    ArrangeClient(new Size(1024, 680));
                    CheckNavigation(root);
                }
                finally { ArrangeClient(size); }
            }
        }
        finally
        {
            Navigation.SelectedIndex = previous;
            capturingSmokePage = false;
        }
    }

    private void CheckNavigation(FrameworkElement root)
    {
        if (Navigation.Items.Count != 8)
            throw new InvalidDataException("Expected all eight navigation items.");
        CheckVisible(LogToggle, root);
        CheckVisible(Navigation, root);
        foreach (ListBoxItem item in Navigation.Items)
            CheckVisible(item, Navigation);
    }

    internal static void CheckVisible(FrameworkElement element, FrameworkElement frame)
    {
        var bounds = element.TransformToAncestor(frame).TransformBounds(new Rect(element.RenderSize));
        var area = new Rect(frame.RenderSize);
        area.Inflate(1, 1); // Allow for device pixel rounding.
        if (!element.IsVisible || element is Image { Source: null } or ItemsControl { HasItems: false } || element.Opacity == 0 ||
            bounds.Width <= 0 || bounds.Height <= 0 || !area.Contains(bounds))
            throw new InvalidDataException($"Missing or clipped {element.Name} ({bounds}) in {frame.Name} ({area}).");
    }
}

public partial class DatasetPage
{
    internal void CaptureSmokeMask(Action save)
    {
        if (Images.SelectedItem is not DatasetImage { Annotated: true } image || image.Path != loadedImage?.Path)
            throw new InvalidDataException("The reopened smoke mask is not selected.");

        // Enlarge the tiny fixture using the editor's own zoom, without resampling the mask.
        double zoom = Scale.ScaleX;
        try
        {
            SetZoom(Math.Floor(Math.Min(Viewport.ViewportWidth / imageWidth, Viewport.ViewportHeight / imageHeight)));
            UpdateLayout();
            save();
            MainWindow.CheckVisible(ImageSource, Viewport);
            MainWindow.CheckVisible(MaskOverlay, Viewport);
        }
        finally { SetZoom(zoom); }
    }
}
