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
        ReviewTools.Visibility = NeedsReviewFilter.Visibility = ReviewedFilter.Visibility =
            supported ? Visibility.Visible : Visibility.Collapsed;
        bool editable = ready && (mask is not null || boxEditing is not null);
        ReviewState.Text = IsDirty ? "작업 중" : loadedImage?.Status ?? "이미지를 선택하세요.";
        SaveNextButton.IsEnabled = editable && IsDirty;
        ReviewButton.IsEnabled = editable && (IsDirty || loadedImage?.Reviewed != true);
        ReviewNextButton.IsEnabled = ReviewButton.IsEnabled;
    }

    private bool ApplySavedReview(JsonElement response, bool requestedReview)
    {
        if (loadedImage is not { } previous)
            return false;
        var updated = previous with { Annotated = true, Reviewed = IsReviewed(response) };
        loadedImage = updated;
        int index = FindImage(previous.Path);
        bool matches = annotationFilter switch
        {
            "unlabeled" => false,
            "reviewed" => updated.Reviewed,
            "needs_review" => !updated.Reviewed,
            _ => true,
        };
        if (index >= 0)
        {
            if (matches)
            {
                source[index] = updated;
                Images.SelectedItem = updated;
            }
            else
            {
                source.RemoveAt(index);
                totalImages--;
            }
        }
        if (response.TryGetProperty("review_error", out var error))
        {
            Note.Text = $"정답은 저장됐습니다. 검수 상태를 저장하지 못했습니다. {error.GetString()}";
            return false;
        }
        Note.Text = updated.Reviewed ? $"{updated.Name} 검수를 완료했습니다." : $"{updated.Name} 정답을 저장했습니다.";
        return !requestedReview || updated.Reviewed;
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

    private async Task SaveAndAdvanceAsync(bool reviewed)
    {
        if (loadedImage is not { } current)
            return;
        int currentIndex = FindImage(current.Path);
        var next = source.ElementAtOrDefault(currentIndex + 1);
        if (!await SaveAnnotationAsync(reviewed))
            return;
        if (next is null && More.Visibility == Visibility.Visible)
        {
            await ReadImagesAsync(true);
            int retainedIndex = FindImage(current.Path);
            int nextIndex = retainedIndex >= 0 ? retainedIndex + 1 : Math.Max(0, currentIndex);
            next = source.ElementAtOrDefault(nextIndex);
        }
        if (next is null)
        {
            Note.Text += " 현재 검색 결과의 마지막 이미지입니다.";
            return;
        }

        loading = true;
        Images.SelectedItem = next;
        Images.ScrollIntoView(next);
        loading = false;
        await ReadAnnotationAsync(next);
    }
}
