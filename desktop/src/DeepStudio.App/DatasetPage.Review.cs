using System.Text.Json;
using System.Windows;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private static bool IsReviewed(JsonElement record) =>
        record.TryGetProperty("reviewed", out var state) && state.ValueKind == JsonValueKind.True;

    private void UpdateReviewControls(bool ready)
    {
        if (ReviewTools is null)
            return;
        bool supported = datasetTask == "segment" || IsBoxTask;
        ReviewTools.Visibility = IsLabeling ? Visibility.Visible : Visibility.Collapsed;
        NeedsReviewFilter.Visibility = ReviewedFilter.Visibility = supported ? Visibility.Visible : Visibility.Collapsed;
        bool editable = ready && (mask is not null || boxEditing is not null);
        ReviewState.Text = IsDirty ? "작업 중" : loadedImage?.Status ?? "이미지를 선택하세요.";
        SaveNextButton.IsEnabled = editable && IsDirty;
        ReviewButton.IsEnabled = editable && (IsDirty || loadedImage?.Reviewed != true);
        ReviewNextButton.IsEnabled = ReviewButton.IsEnabled;
    }

    private int FindImage(string path)
    {
        for (int i = 0; i < source.Count; i++)
            if (source[i].Path == path)
                return i;
        return -1;
    }

    private async void Review(object sender, RoutedEventArgs e) => await SaveAnnotationAsync(reviewed: true);
    private async void SaveAndNext(object sender, RoutedEventArgs e) => await SaveAndAdvanceAsync(false);
    private async void ReviewAndNext(object sender, RoutedEventArgs e) => await SaveAndAdvanceAsync(true);

    private Task<bool> SaveAndAdvanceAsync(bool reviewed) => SaveAnnotationAsync(reviewed, advance: true);

    internal async Task<bool> SaveAnnotationAsync(bool reviewed = false, bool advance = false)
    {
        if (workspace is null || loadedImage is not { } image || loading || WorkspaceBusy() ||
            stroking || IsDrawingBox || polygonPoints.Count != 0 || (!reviewed && !IsDirty))
            return false;
        SetLoading(true);
        try
        {
            JsonElement record;
            if (boxEditing is { } boxes)
            {
                record = await workspace.RequestAsync("boxes_save", new
                {
                    project_path = loadedProject, split = loadedSplit, path = image.Path, revision,
                    project_digest = workspace.DatasetDigest, reviewed,
                    annotations = boxes.Rows.Select(row => new { class_id = row.ClassId, coordinates = row.Coordinates }),
                });
            }
            else if (mask is { } editor)
            {
                record = await workspace.RequestAsync("mask_save", new
                {
                    project_path = loadedProject, split = loadedSplit, path = image.Path, revision,
                    project_digest = workspace.DatasetDigest, reviewed, indices_b64 = Convert.ToBase64String(editor.Pixels.Span),
                });
            }
            else return false;

            revision = Text(record, "revision");
            workspace.AcceptDatasetRevision(record);
            boxEditing?.MarkSaved();
            if (mask is not null)
            {
                mask.MarkSaved();
                LoadMaskObjects(record, replaceEditor: false);
            }
            await FinishDraftAsync();
            return await ApplySavedReviewAsync(record, reviewed, advance);
        }
        catch (Exception error) { Note.Text = error.Message; return false; }
        finally { SetLoading(false); }
    }

    private async Task<bool> ApplySavedReviewAsync(JsonElement response, bool requestedReview = false,
        bool advance = false, string? confirmation = null)
    {
        if (loadedImage is not { } previous)
            return false;
        var updated = previous with { Annotated = true, Reviewed = IsReviewed(response), Regions = CurrentRegions(), Problem = false };
        loadedImage = updated;
        int index = FindImage(previous.Path);
        bool matches = annotationFilter switch
        {
            "unlabeled" => false,
            "reviewed" => updated.Reviewed,
            "needs_review" => !updated.Reviewed,
            _ => true,
        };
        bool removed = index >= 0 && !matches;
        if (removed)
        {
            source.RemoveAt(index);
            totalImages--;
            ClearMask();
        }
        else if (index >= 0)
        {
            source[index] = updated;
            Images.SelectedItem = updated;
        }

        bool saved = !requestedReview || updated.Reviewed;
        if (response.TryGetProperty("review_error", out var error))
        {
            confirmation = $"정답은 저장됐습니다. 검수 상태를 저장하지 못했습니다. {error.GetString()}";
            saved = false;
        }
        confirmation ??= updated.Reviewed ? $"{updated.Name} 검수를 완료했습니다." : $"{updated.Name} 정답을 저장했습니다.";
        Note.Text = confirmation;
        if (!removed && (!saved || !advance))
            return saved;

        // A completed item drops out of e.g. '검수 대기'. The next item now has
        // the same index, even when it has to be fetched from another page.
        int target = removed ? index : index + 1;
        if (target >= source.Count && More.Visibility == Visibility.Visible)
        {
            int count = source.Count;
            SetLoading(false);
            await ReadImagesAsync(true);
            if (count == source.Count && More.Visibility == Visibility.Visible)
                return saved;
        }
        if (removed && target >= source.Count)
            target = source.Count - 1;
        if (source.ElementAtOrDefault(target) is not { } next)
        {
            Note.Text = confirmation + (removed ? " 필터에 남은 이미지가 없습니다." : " 현재 검색 결과의 마지막 이미지입니다.");
            return saved;
        }

        loading = true;
        Images.SelectedItem = next;
        Images.ScrollIntoView(next);
        await ReadAnnotationAsync(next);
        if (mask is not null || boxEditing is not null)
            Note.Text = confirmation;
        return saved;
    }
}
