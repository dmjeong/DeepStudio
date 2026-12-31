using System.Diagnostics;
using System.IO;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace DeepStudio.App;

public partial class ReviewPage
{
    // Invoked only with the temporary synthetic archive from scripts/review_fixture.py.
    internal async Task<string> VerifyFindingsAsync(string id)
    {
        Activate();
        await RestoreRunAsync(id, true);
        await Dispatcher.Yield(DispatcherPriority.ContextIdle);
        if (workspace is null || Rows.Items.Count != 3 || Rows.SelectedItem is not Row row ||
            FindingList.Items.Count != 4 || !row.FindingSummary.Contains("crack 2"))
            throw new InvalidDataException($"합성 다중 검출을 불러오지 못했습니다. {Note.Text} {FindingTitle.Text}");
        var first = Original.Source;
        var result = Result.Source;
        var truth = truthImage;
        var original = originalImage;
        if (original is null || result is not BitmapSource prediction || truth is null)
            throw new InvalidDataException("합성 원본, 결과, 정답 중 누락된 이미지가 있습니다.");

        static byte[] Pixels(BitmapSource source)
        {
            var rgb = new FormatConvertedBitmap(source, PixelFormats.Rgb24, null, 0);
            var pixels = new byte[rgb.PixelWidth * rgb.PixelHeight * 3];
            rgb.CopyPixels(pixels, rgb.PixelWidth * 3, 0);
            return pixels;
        }

        async Task<double> Read(bool fast, bool verify)
        {
            var start = Stopwatch.GetTimestamp();
            var reply = await workspace.RequestAsync("inference_image", ImageQuery(row, DefaultView, fast: fast));
            var frame = await Task.Run(() => ReadFrame(reply, row.Index));
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            if (verify && (frame.Original is null || frame.Result is null || frame.Truth is null ||
                !Pixels(original).SequenceEqual(Pixels(frame.Original)) ||
                !Pixels(prediction).SequenceEqual(Pixels(frame.Result)) ||
                !Pixels(truth).SequenceEqual(Pixels(frame.Truth))))
                throw new InvalidDataException("원본·예측·정답 미리보기 픽셀이 다릅니다.");
            return ms;
        }

        double[] png = new double[5], rgb = new double[5];
        await Read(false, true);
        await Read(true, true);
        for (int i = 0; i < png.Length; i++)
        {
            if (i % 2 == 0) png[i] = await Read(false, false);
            rgb[i] = await Read(true, false);
            if (i % 2 != 0) png[i] = await Read(false, false);
        }
        // Move away and back without waiting for stale work. Observe both
        // images and the per-object list before the next dispatcher pass.
        Rows.SelectedIndex = 1;
        Rows.SelectedIndex = 2;
        var start = Stopwatch.GetTimestamp();
        Rows.SelectedIndex = 0;
        UpdateLayout();
        double revisit = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (Original.Source != first || Result.Source != result || FindingList.Items.Count != 4)
            throw new InvalidDataException("빠르게 되돌아올 때 결과 목록이 달라졌습니다.");
        FindingList.SelectedIndex = 1;
        if (FindingList.SelectedItem is not Finding { Name: "FM" } ||
            ResultHighlight.Points?.Count != 4 || SourceHighlight.Points != ResultHighlight.Points)
            throw new InvalidDataException("원본과 추론 결과의 선택 영역이 일치하지 않습니다.");
        return $"Synthetic 2048x2048, 1200px overview: request through decoded bitmaps median n=5 " +
               $"PNG={png.Order().ElementAt(2):F1}ms RGB={rgb.Order().ElementAt(2):F1}ms, " +
               $"cached selection+layout n=1 {revisit:F1}ms. Three planes pixel-identical; four findings, paired highlight.";
    }
}
