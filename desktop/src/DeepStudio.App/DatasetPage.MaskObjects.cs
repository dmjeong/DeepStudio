using System.Text.Json;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private sealed record MaskObject(string Id, string Caption);
    private byte[] hiddenMaskBits = [];
    private byte[]? maskDisplayBaseline;

    private void LoadMaskObjects(JsonElement record, bool replaceEditor)
    {
        var selected = MaskObjectsList.SelectedItems.OfType<MaskObject>().Select(item => item.Id).ToHashSet();
        bool refreshOverlay = replaceEditor || hiddenMaskBits.Length > 0;
        hiddenMaskBits = ReadBits(record, "hidden_bits_b64");
        byte[]? pixels = replaceEditor || hiddenMaskBits.Length > 0
            ? Convert.FromBase64String(Text(record, "indices_b64")) : null;
        maskDisplayBaseline = hiddenMaskBits.Length == 0 ? null : pixels;
        if (replaceEditor)
        {
            ClearMaskSelection();
            mask = new(imageWidth, imageHeight, pixels, ReadBits(record, "locked_bits_b64"));
            overlay = new(imageWidth, imageHeight, 96, 96, PixelFormats.Bgra32, null);
            MaskOverlay.Source = overlay;
        }
        if (refreshOverlay || hiddenMaskBits.Length > 0)
            Render(0, 0, imageWidth, imageHeight);

        var names = record.GetProperty("class_names").EnumerateArray().Select(item => item.GetString() ?? "").ToArray();
        var objects = record.GetProperty("objects").EnumerateArray().Select((item, index) =>
        {
            int classId = item.GetProperty("class_id").GetInt32();
            string name = classId == 255 ? "학습 제외" : (uint)classId < names.Length ? names[classId] : $"{classId}";
            string id = Text(item, "id");
            string title = item.TryGetProperty("row", out var row) && item.TryGetProperty("column", out var column)
                ? $"R{row.GetInt32():00} C{column.GetInt32():00}" : id.StartsWith("base:") ? "PNG" : $"{index + 1}";
            if (item.TryGetProperty("locked", out var locked) && locked.GetBoolean()) title += " · 잠금";
            if (item.TryGetProperty("hidden", out var hidden) && hidden.GetBoolean()) title += " · 숨김";
            return new MaskObject(id, $"{title} · {name}");
        }).ToArray();
        MaskObjectsList.ItemsSource = objects;
        foreach (var item in objects.Where(item => selected.Contains(item.Id)))
            MaskObjectsList.SelectedItems.Add(item);
    }

    private bool IsMaskObjectHidden(int index, byte classId) =>
        maskDisplayBaseline is { } baseline && baseline[index] == classId &&
        (hiddenMaskBits[index >> 3] & (1 << (index & 7))) != 0;

    private static byte[] ReadBits(JsonElement record, string property) =>
        record.TryGetProperty(property, out var bits) && bits.GetString() is string value
            ? Convert.FromBase64String(value) : [];

    private void ClearMaskObjects()
    {
        hiddenMaskBits = [];
        maskDisplayBaseline = null;
        if (MaskObjectsList is not null)
            MaskObjectsList.ItemsSource = null;
    }

    private void ChangeMaskObjectSelection(object sender, SelectionChangedEventArgs e) => UpdateControls();

    private void UpdateMaskObjectControls(bool ready)
    {
        if (MaskObjectActions is null)
            return;
        MaskObjectActions.IsEnabled = ready && mask is { IsDirty: false } && MaskObjectsList.SelectedItems.Count > 0;
        MaskObjectActions.ToolTip = mask?.IsDirty == true ? "먼저 편집한 정답을 저장하세요." : null;
        SplitMaskObjectButton.IsEnabled = MaskObjectActions.IsEnabled && MaskObjectsList.SelectedItems.Count == 1;
    }

    private async void ChangeMaskObjectFlag(object sender, RoutedEventArgs e)
    {
        if (workspace is null || loadedImage is not { } image || !MaskObjectActions.IsEnabled || sender is not Button button)
            return;
        var ids = MaskObjectsList.SelectedItems.OfType<MaskObject>().Select(item => item.Id).ToArray();
        var (flag, value) = (button.Tag as string) switch
        {
            "lock" => ("locked", true),
            "unlock" => ("locked", false),
            "hide" => ("hidden", true),
            _ => ("hidden", false),
        };
        await SaveMaskObjectFlagAsync(image, ids, flag, value);
    }

    private async Task<bool> SaveMaskObjectFlagAsync(DatasetImage image, string[] ids, string flag, bool value)
    {
        if (workspace is null || mask is not { IsDirty: false } || ids.Length == 0)
            return false;
        SetLoading(true);
        try
        {
            var record = await workspace.RequestAsync("mask_properties", new
            {
                project_path = loadedProject, project_digest = workspace.DatasetDigest, split = loadedSplit, path = image.Path,
                revision, object_ids = ids, flag, value,
            });
            revision = Text(record, "revision");
            workspace.AcceptDatasetRevision(record);
            LoadMaskObjects(record, replaceEditor: true);
            BeginDraftTracking();
            ApplySavedReview(record, requestedReview: false);
            Note.Text = $"선택한 객체 {ids.Length}개의 표시·잠금 상태를 저장했습니다.";
            return true;
        }
        catch (Exception error) { Note.Text = error.Message; return false; }
        finally { SetLoading(false); }
    }

    private async void SplitMaskObject(object sender, RoutedEventArgs e)
    {
        if (workspace is null || loadedImage is not { } image || !SplitMaskObjectButton.IsEnabled ||
            MaskObjectsList.SelectedItem is not MaskObject item)
            return;
        SetLoading(true);
        try
        {
            string expected = revision;
            Task<JsonElement> Request(bool apply) => workspace.RequestAsync("mask_components", new
            {
                project_path = loadedProject, project_digest = workspace.DatasetDigest, split = loadedSplit,
                path = image.Path, revision = expected, object_id = item.Id, apply,
            });
            var preview = await Request(false);
            var bounds = preview.GetProperty("bounds").EnumerateArray().Select(entry =>
                entry.EnumerateArray().Select(value => value.GetInt32()).ToArray()).ToArray();
            if (bounds.Length < 2)
            {
                Note.Text = bounds.Length == 0 ? "현재 보이는 객체 픽셀이 없습니다." : "선택 영역은 이미 하나로 연결되어 있습니다.";
                return;
            }

            ClearMaskSelection();
            double opacity = BoxOverlay.Opacity;
            bool confirmed;
            try
            {
                BoxOverlay.Opacity = 1;
                BoxOverlay.Show([.. bounds.Select(rect => BoxLabel.Rectangle(-1,
                    new((double)rect[0] / imageWidth, (double)rect[1] / imageHeight),
                    new((double)(rect[0] + rect[2]) / imageWidth, (double)(rect[1] + rect[3]) / imageHeight)))],
                    -1, null, -1, [], MaskSelectionColors);
                confirmed = MessageBox.Show(Window.GetWindow(this),
                    $"표시한 {bounds.Length:N0}개의 연결 영역으로 객체를 나눌까요? 원본 마스크 픽셀과 구멍을 유지합니다.",
                    "연결 부분 나누기", MessageBoxButton.YesNo, MessageBoxImage.Question,
                    MessageBoxResult.No) == MessageBoxResult.Yes;
            }
            finally
            {
                ShowBoxes();
                BoxOverlay.Opacity = opacity;
            }
            if (!confirmed)
                return;

            var record = await Request(true);
            if (!record.GetProperty("split").GetBoolean())
                return;
            revision = Text(record, "revision");
            workspace.AcceptDatasetRevision(record);
            LoadMaskObjects(record, replaceEditor: true);
            BeginDraftTracking();
            ApplySavedReview(record, requestedReview: false);
            var created = record.GetProperty("object_ids").EnumerateArray().Select(value => value.GetString()).ToHashSet();
            foreach (var child in MaskObjectsList.Items.OfType<MaskObject>().Where(child => created.Contains(child.Id)))
                MaskObjectsList.SelectedItems.Add(child);
            Note.Text = $"{bounds.Length:N0}개 객체로 나눴습니다. 정답 마스크 픽셀은 같습니다.";
        }
        catch (Exception error) { Note.Text = error.Message; }
        finally { SetLoading(false); }
    }

    private async Task VerifyMaskObjectFlagsAsync(int x, int y)
    {
        var image = loadedImage ?? throw new InvalidDataException("선택한 영상이 없습니다.");
        var ids = MaskObjectsList.Items.OfType<MaskObject>().Select(item => item.Id).ToArray();
        if (mask is null || ids.Length == 0)
            throw new InvalidDataException("선택할 마스크 객체가 없습니다.");
        var before = mask.Pixels.ToArray();
        int at = y * imageWidth + x;
        byte value = before[at];
        var rgba = new byte[4];
        if (!await SaveMaskObjectFlagAsync(image, ids, "hidden", true) ||
            !IsMaskObjectHidden(at, value) || mask?.Pixels.Span.SequenceEqual(before) != true)
            throw new InvalidDataException("숨김 후 표시 상태와 저장 픽셀을 구분하지 못했습니다.");
        overlay?.CopyPixels(new Int32Rect(x, y, 1, 1), rgba, 4, 0);
        if (rgba[3] != 0)
            throw new InvalidDataException("숨긴 객체가 편집 캔버스에 표시됩니다.");

        if (!await SaveMaskObjectFlagAsync(image, ids, "hidden", false) || IsMaskObjectHidden(at, value) ||
            !await SaveMaskObjectFlagAsync(image, ids, "locked", true) || mask is not { } locked)
            throw new InvalidDataException("여러 객체를 표시하거나 잠그지 못했습니다.");
        locked.BeginStroke(x, y, 0, 0);
        if (locked.EndStroke() || locked.Pixels.Span[at] != value)
            throw new InvalidDataException("잠긴 객체의 픽셀이 변경됐습니다.");
        if (!await SaveMaskObjectFlagAsync(image, ids, "locked", false))
            throw new InvalidDataException("선택한 객체의 잠금을 풀지 못했습니다.");
    }
}
