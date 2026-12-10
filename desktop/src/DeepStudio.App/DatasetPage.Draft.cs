using System.Collections.Immutable;
using System.IO;
using System.Windows;
using System.Windows.Threading;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private static readonly SemaphoreSlim DraftWrites = new(1);
    private DispatcherTimer? draftTimer;
    private DraftOrigin? draftOrigin;
    private string draftClassContract = "";
    private long draftMaskRevision;
    private ImmutableArray<BoxLabel> draftBoxRows;
    private string DraftDirectory => Path.Combine(
        Environment.GetEnvironmentVariable("DEEPSTUDIO_STATE_DIR") ??
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DeepVisionStudio"),
        "wpf-annotation-drafts");

    private void BeginDraftTracking()
    {
        draftTimer?.Stop();
        draftOrigin = loadedImage is not null && (mask is not null || boxEditing is not null)
            ? DraftOrigin.Read(loadedProject, loadedImage.Path, datasetTask, revision, draftClassContract) : null;
        draftMaskRevision = mask?.EditRevision ?? 0;
        draftBoxRows = boxEditing?.Rows ?? default;
        ShowDraftActions();
    }

    private void QueueDraft(bool ready)
    {
        if (!ready || draftOrigin is null || draftOrigin.Image != loadedImage?.Path)
            return;
        long currentMask = mask?.EditRevision ?? 0;
        var currentBoxes = boxEditing?.Rows ?? default;
        if (draftMaskRevision == currentMask && draftBoxRows == currentBoxes)
            return;
        draftMaskRevision = currentMask;
        draftBoxRows = currentBoxes;
        draftTimer ??= CreateDraftTimer();
        draftTimer.Stop();
        draftTimer.Start();
    }

    private DispatcherTimer CreateDraftTimer()
    {
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(900) };
        timer.Tick += async (_, _) =>
        {
            timer.Stop();
            if (draftOrigin is not { } origin || origin.Image != loadedImage?.Path || stroking || IsDrawingBox || loading)
                return;
            var draft = IsDirty ? new AnnotationDraft(origin, mask?.Pixels.ToArray(), boxEditing?.Rows.Select(
                row => new DraftBox(row.ClassId, row.Coordinates.ToArray())).ToArray()) : null;
            try { await ModifyDraftAsync(origin, draft); }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException)
            {
                if (draftOrigin == origin)
                    Note.Text = $"편집 초안을 기록할 수 없습니다. {error.Message}";
            }
            ShowDraftActions();
        };
        return timer;
    }

    private async Task ModifyDraftAsync(DraftOrigin origin, AnnotationDraft? draft)
    {
        string path = AnnotationDraft.Location(DraftDirectory, origin);
        await DraftWrites.WaitAsync();
        try
        {
            await Task.Run(() =>
            {
                if (draft is not null) draft.Save(path);
                else if (File.Exists(path)) File.Delete(path);
            });
        }
        finally { DraftWrites.Release(); }
    }

    private void ShowDraftActions()
    {
        if (DraftActions is null) return;
        DraftActions.Visibility = draftOrigin is { } origin && origin.Image == loadedImage?.Path &&
            File.Exists(AnnotationDraft.Location(DraftDirectory, origin)) ? Visibility.Visible : Visibility.Collapsed;
    }

    private async Task FinishDraftAsync()
    {
        draftTimer?.Stop();
        var previous = draftOrigin;
        BeginDraftTracking();
        if (previous is null)
            return;
        try { await ModifyDraftAsync(previous, null); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Note.Text = $"정답은 저장됐지만 초안 파일을 제거하지 못했습니다. {error.Message}";
        }
        ShowDraftActions();
    }

    private async void RestoreDraft(object sender, RoutedEventArgs e) => await RestorePublishedDraftAsync();

    private async Task<bool> RestorePublishedDraftAsync()
    {
        if (workspace is null || loading || WorkspaceBusy() || IsDirty || draftOrigin is not { } origin)
            return false;
        SetLoading(true);
        try
        {
            string path = AnnotationDraft.Location(DraftDirectory, origin);
            var label = await workspace.RequestAsync(IsBoxTask ? "boxes_open" : "mask_open",
                new { project_path = origin.Project, split = loadedSplit, path = origin.Image });
            var current = DraftOrigin.Read(origin.Project, origin.Image, origin.Task, Text(label, "revision"),
                label.GetProperty("class_names").GetRawText());
            var draft = await Task.Run(() => AnnotationDraft.Restore(path, current));
            if (mask is not null && draft.Pixels is { } pixels)
            {
                var valid = new bool[256];
                valid[0] = valid[255] = true;
                foreach (var entry in Classes.Items.OfType<Label>())
                    if (entry.Id is >= 0 and < 255) valid[entry.Id] = true;
                if (pixels.Any(pixel => !valid[pixel]))
                    throw new InvalidDataException("초안에 현재 프로젝트에 없는 클래스가 있습니다.");
                mask.RestoreDraft(pixels);
                RenderChanges();
            }
            else if (boxEditing is not null && draft.Boxes is { } boxes)
            {
                var labels = boxes.Select(ReadDraftBox).ToArray();
                boxEditing.RestoreDraft(labels);
                RedrawBoxes();
            }
            else throw new InvalidDataException("초안의 라벨 형식이 현재 도구와 다릅니다.");
            Note.Text = "초안을 불러왔습니다. 정답 저장을 누르면 라벨에 적용됩니다.";
            return true;
        }
        catch (Exception error) { Note.Text = error.Message; return false; }
        finally { SetLoading(false); }

        BoxLabel ReadDraftBox(DraftBox row)
        {
            if (!boxNames.ContainsKey(row.ClassId) || row.Coordinates.Length != (datasetTask == "obb" ? 8 : 4) ||
                row.Coordinates.Any(value => !double.IsFinite(value) || value < 0 || value > 1))
                throw new InvalidDataException("초안의 박스 형식이나 클래스가 다릅니다.");
            var label = new BoxLabel(row.ClassId, [.. row.Coordinates]);
            if (label.Corners.Any(point => point.X < -1e-7 || point.X > 1 + 1e-7 || point.Y < -1e-7 || point.Y > 1 + 1e-7))
                throw new InvalidDataException("초안의 박스가 원본 영역을 벗어납니다.");
            return label;
        }
    }

    private async void ForgetDraft()
    {
        draftTimer?.Stop();
        if (draftOrigin is not { } origin)
            return;
        try { await ModifyDraftAsync(origin, null); }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            if (draftOrigin == origin)
                Note.Text = $"초안을 삭제할 수 없습니다. {error.Message}";
        }
        ShowDraftActions();
    }

    private async void DeleteDraft(object sender, RoutedEventArgs e)
    {
        if (loading || IsDirty || draftOrigin is not { } origin)
            return;
        try
        {
            await ModifyDraftAsync(origin, null);
            ShowDraftActions();
        }
        catch (Exception error) { Note.Text = error.Message; }
    }
}
