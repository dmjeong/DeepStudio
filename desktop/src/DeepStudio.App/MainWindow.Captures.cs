using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace DeepStudio.App;

internal enum SmokePage { Project, Dataset, Training, Inference, Export, Generation, Models, Vlm, Analysis }

public partial class MainWindow
{
    private const int CaptureWidth = 1440, CaptureHeight = 900;
    private string? captureDirectory;
    private bool capturingSmokePage;
    private FrameworkElement? captureRoot;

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

        // The runner can constrain the native window to 1044×787 even with WindowStyle.None.
        // A Canvas measures its child without the platform limit, keeping the real WPF controls
        // connected to their window, resources and data context while we render the client area.
        captureRoot = (FrameworkElement)Content;
        Content = null;
        Content = new Canvas { Children = { captureRoot } };
        WindowStyle = WindowStyle.None;
        ResizeMode = ResizeMode.NoResize;
        Width = CaptureWidth;
        Height = CaptureHeight;
    }

    internal async Task CaptureSmokePageAsync(SmokePage page, string? fileName = null)
    {
        if (captureDirectory is null || captureRoot is null)
            return;

        // Other pages have already been populated by the E2E assertions. Do not start another
        // asynchronous refresh from SelectionChanged while capturing or restoring the selection.
        if (page == SmokePage.Generation)
            await Generation.GenerateSmokeSamplesAsync();
        int previous = Navigation.SelectedIndex;
        capturingSmokePage = true;
        try
        {
            Navigation.SelectedIndex = (int)page;
            await Dispatcher.Yield(DispatcherPriority.ContextIdle);
            var root = captureRoot;
            var size = new Size(CaptureWidth, CaptureHeight);
            void ArrangeClient(Size client)
            {
                root.Width = client.Width;
                root.Height = client.Height;
                UpdateLayout();
                if (root.RenderSize != client)
                    throw new InvalidDataException($"Expected a {client} WPF client area, got {root.RenderSize}.");
            }
            ArrangeClient(size);
            await Dispatcher.Yield(DispatcherPriority.ContextIdle);

            void Save()
            {
                var bitmap = new RenderTargetBitmap(CaptureWidth, CaptureHeight, 96, 96, PixelFormats.Pbgra32);
                bitmap.Render(root);
                var encoder = new PngBitmapEncoder();
                encoder.Frames.Add(BitmapFrame.Create(bitmap));
                string name = fileName ?? $"{(int)page + 1:00}-{page.ToString().ToLowerInvariant()}.png";
                using var output = File.Create(Path.Combine(captureDirectory, name));
                encoder.Save(output);
            }

            Save();

            // Save first so a layout regression still leaves a diagnostic artifact.
            CheckLayout();
            if (page is SmokePage.Dataset or SmokePage.Training or SmokePage.Inference or SmokePage.Generation or SmokePage.Vlm or SmokePage.Analysis)
            {
                try
                {
                    ArrangeClient(new Size(1024, 680));
                    await Dispatcher.Yield(DispatcherPriority.ContextIdle);
                    CheckLayout();
                }
                finally { ArrangeClient(size); }
            }

            void CheckLayout()
            {
                CheckNavigation(root);
                if (page == SmokePage.Analysis)
                {
                    CheckVisible(Analysis.RunScroll, Analysis);
                    CheckVisible(Analysis.Scoreboard, Analysis);
                    CheckVisible(Analysis.SaveReport, Analysis);
                    if (Analysis.Tabs.SelectedIndex == 0)
                    {
                        CheckVisible(Analysis.Chart, Analysis);
                        if (Analysis.Chart.ActualHeight < 80 || Analysis.Chart.SeriesCount < 2)
                            throw new InvalidDataException($"Missing or clipped model analysis curves: {Analysis.Chart.RenderSize}.");
                    }
                    else CheckVisible(Analysis.Tabs.SelectedIndex switch
                    {
                        1 => Analysis.Scores, 2 => Analysis.Settings, 3 => Analysis.EpochTable, 5 => Analysis.ExperimentScroll, _ => (FrameworkElement)Analysis.Logs
                    }, Analysis);
                }
                if (page == SmokePage.Dataset)
                    Dataset.CheckEditorLayout();
                if (page == SmokePage.Training)
                {
                    CheckVisible(Dashboard.BestMetricCards, TrainPage);
                    if (DeviceInput.SelectedValue as string != "cpu" || AmpInput.IsVisible)
                        throw new InvalidDataException("CUDA AMP must not be offered in CPU training mode.");
                }
                if (page == SmokePage.Inference)
                {
                    CheckVisible(Review.Original, Review);
                    CheckVisible(Review.Result, Review);
                    CheckVisible(Review.NextPageButton, Review);
                }
                if (page == SmokePage.Generation)
                {
                    CheckVisible(Generation.GeneratePreview, Generation);
                    CheckVisible(Generation.Original, Generation);
                    CheckVisible(Generation.Preview, Generation);
                    CheckVisible(Generation.Mask, Generation);
                }
                if (page == SmokePage.Vlm)
                {
                    CheckVisible(VlmReview.Preview, VlmReview);
                    CheckVisible(VlmReview.ReviewStart, VlmReview);
                    CheckVisible(VlmReview.Results, VlmReview);
                }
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
        if (Navigation.Items.Count != Enum.GetValues<SmokePage>().Length)
            throw new InvalidDataException("Expected one navigation item per workspace page.");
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
    internal void CheckEditorLayout()
    {
        if (Images.SelectedItem is not DatasetImage { Annotated: true } image || image.Path != loadedImage?.Path)
            throw new InvalidDataException("The reopened smoke annotation is not selected.");
        MainWindow.CheckVisible(Images, this);
        MainWindow.CheckVisible(Classes, this);
        MainWindow.CheckVisible(IsBoxTask ? DrawBoxTool : BrushTool, this);
        MainWindow.CheckVisible(UndoButton, this);
        MainWindow.CheckVisible(SaveButton, this);
        MainWindow.CheckVisible(ReviewNextButton, this);
        MainWindow.CheckVisible(FitButton, this);
        MainWindow.CheckVisible(ImageSource, Viewport);
        MainWindow.CheckVisible(IsBoxTask ? BoxOverlay : MaskOverlay, Viewport);
        var center = Canvas.TranslatePoint(new(imageWidth / 2d, imageHeight / 2d), Viewport);
        if (Scale.ScaleX <= 1 || Math.Abs(center.X - Viewport.ActualWidth / 2) > 2 ||
            Math.Abs(center.Y - Viewport.ActualHeight / 2) > 2)
            throw new InvalidDataException($"Small editor image did not auto-fit: {Scale.ScaleX}, center {center} in {Viewport.RenderSize}, " +
                $"viewport {Viewport.ViewportWidth}×{Viewport.ViewportHeight}, offset {Viewport.HorizontalOffset},{Viewport.VerticalOffset}.");
    }
}

public partial class GenerationPage
{
    internal async Task GenerateSmokeSamplesAsync()
    {
        await ActivateAsync();
        if (Rules.ItemsSource is not Rule[] rules || rules.Length != 1 || rules[0].Name != "crack")
            throw new InvalidDataException($"Expected the synthetic segmentation fixture. {Note.Text}");
        rules[0].Selected = true;
        Rules.Items.Refresh();
        SizeMin.Text = "15";
        SizeMax.Text = "30";
        StrengthMin.Text = "65";
        StrengthMax.Text = "95";
        await GenerateAsync();
        if (Samples.Items.Count == 0 || Preview.Source is null || Original.Source is null || Mask.Source is null)
            throw new InvalidDataException($"Missing generated sample or mask. {Note.Text}");
        // A failed or pending batch switch must not publish the previous selection.
        var batch = (Batch)Batches.SelectedItem;
        ((Sample[])Samples.ItemsSource)[0].Approved = true;
        Batches.SelectedItem = null;
        if (Samples.Items.Count != 0 || Preview.Source is not null || Mask.Source is not null)
            throw new InvalidDataException("The previous batch's samples were retained.");
        loading = true;
        try { Batches.SelectedItem = batch; }
        finally { loading = false; }
        if (!await SelectBatchAsync(batch) || ((Sample[])Samples.ItemsSource).Any(row => row.Approved))
            throw new InvalidDataException($"The batch could not reload with a clean review state. {Note.Text}");
    }
}
