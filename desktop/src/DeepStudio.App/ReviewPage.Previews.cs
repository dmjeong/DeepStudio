using System.IO;
using System.Text.Json;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace DeepStudio.App;

public partial class ReviewPage
{
    // Rows have reference identity and belong to exactly one results page.
    private sealed record ViewKey(Row Row, int Region, bool Saved, SegmentRules? Rules,
        bool Cam, double Opacity, double Low, double High);
    private sealed record ReviewFrame(BitmapSource? Original, BitmapSource? Result, BitmapSource? Truth,
        int Width, int Height, bool HasCam, Region[] Regions, bool Filtered, int Defects, string Metrics, FindingSet Findings);

    private readonly SelectionPreviewCache<ViewKey, ReviewFrame> reviewFrames = new();
    private int previousResultPosition = -1;

    private static BitmapSource? ReadPlane(JsonElement reply, string name)
    {
        // Older engines, non-RGB data and original-size detail views use PNG.
        if (!reply.TryGetProperty(name + "_rgb", out var plane)) return Decode(reply, name + "_png");
        int width = reply.GetProperty("preview_width").GetInt32();
        int height = reply.GetProperty("preview_height").GetInt32();
        var bytes = plane.GetBytesFromBase64();
        if (width is < 1 or > 1200 || height is < 1 or > 1200 || bytes.Length != width * height * 3)
            throw new InvalidDataException("미리보기 픽셀 크기가 올바르지 않습니다.");
        var image = BitmapSource.Create(width, height, 96, 96, PixelFormats.Rgb24, null, bytes, width * 3);
        image.Freeze();
        return image;
    }

    // Parse and freeze everything together off the dispatcher. The cache must not
    // keep the response JsonElement alive: it owns all three base64 payloads.
    private static ReviewFrame ReadFrame(JsonElement image, int index)
    {
        if (image.GetProperty("index").GetInt32() != index)
            throw new InvalidDataException("선택한 이미지 번호와 추론 결과가 다릅니다.");
        var original = ReadPlane(image, "original");
        var result = image.TryGetProperty("result_is_original", out var same) && same.ValueKind == JsonValueKind.True
            ? original : ReadPlane(image, "result");
        var truth = ReadPlane(image, "ground_truth");
        bool hasCam = image.TryGetProperty("cam_available", out var available) && available.ValueKind == JsonValueKind.True;
        bool filtered = image.GetProperty("filtered").GetBoolean();
        var regions = image.GetProperty("regions").EnumerateArray().Select((item, i) =>
            new Region(i, $"{Text(item, "name")} · {item.GetProperty("area_px").GetInt32():N0} px")).ToArray();
        var evaluation = image.GetProperty("evaluation");
        string metrics = evaluation.ValueKind == JsonValueKind.Object && evaluation.TryGetProperty("per_class", out var classes)
            ? (filtered ? "기준 적용 전 픽셀 IoU  ·  " : "") +
              string.Join("  ·  ", classes.EnumerateArray().Select(item => $"{Text(item, "name")} IoU {Number(item, "iou"):P1}"))
            : evaluation.ValueKind == JsonValueKind.Object ? Text(evaluation, "reason") : Text(image, "error");
        return new(original, result, truth, (int?)Number(image, "source_width") ?? original?.PixelWidth ?? 0,
            (int?)Number(image, "source_height") ?? original?.PixelHeight ?? 0, hasCam, regions, filtered,
            image.GetProperty("defects").GetArrayLength(), metrics, ReadFindings(image));
    }

    private Task<ReviewFrame?> GetFrameAsync(Row row, int regionId, Func<bool> wanted)
    {
        var key = new ViewKey(row, regionId, archived, overrides, Cam.IsChecked == true,
                              CamOpacity.Value, CamLow.Value, CamHigh.Value);
        return reviewFrames.GetAsync(key, wanted, async () =>
        {
            var image = await workspace!.RequestAsync("inference_image", ImageQuery(row, regionId));
            return await Task.Run(() => ReadFrame(image, row.Index));
        });
    }

    private async Task PrefetchResultAsync(int revision, int position)
    {
        int next = position + (position < previousResultPosition ? -1 : 1);
        previousResultPosition = position;
        bool Wanted() => revision == imageRevision && ResultsPane.IsVisible && !ShowingInputs &&
            GridMode.IsChecked != true && Rows.SelectedIndex == position && workspace?.CanEdit == true;
        await Task.Delay(100);
        if (!Wanted() || next < 0 || next >= Rows.Items.Count || Rows.Items[next] is not Row row) return;
        try { await GetFrameAsync(row, DefaultView, Wanted); }
        catch (Exception error)
        {
            // A failed speculative read is never cached. Report only if the user opens it.
            System.Diagnostics.Trace.WriteLine(error.Message);
        }
    }
}
