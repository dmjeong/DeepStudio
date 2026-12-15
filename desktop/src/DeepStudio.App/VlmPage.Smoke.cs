using System.Windows;

namespace DeepStudio.App;

public partial class VlmPage
{
    internal int ModelCount => Model.Items.Count;

    internal async Task<bool> VerifyPreviewAsync(string image)
    {
        // Losing focus to the review button starts a preview before Click runs.
        // The first click must use that request, without starting a GPU job here.
        ImagePath.Text = image;
        var preview = LoadPreviewAsync();
        int request = previewRequest;
        var review = PrepareReviewAsync();
        if (!review.IsCompleted && await PrepareReviewAsync())
            return false;
        if (!await review || !preview.IsCompletedSuccessfully || previewRequest != request ||
            currentPath != image || Preview.Source is null || imageWidth <= 0 || imageHeight <= 0 ||
            EmptyImage.Visibility != Visibility.Collapsed || Dimensions.Text != $"{imageWidth} × {imageHeight} px")
            return false;

        // Exercise each mode and the worker's review output without starting a job.
        Roi.Text = $"0,0,{imageWidth},{imageHeight}";
        Modes.SelectedItem = TrainMode;
        if (TrainActions.Visibility != Visibility.Visible || ReviewStart.Visibility != Visibility.Collapsed ||
            !Folders.IsExpanded || Results.SelectedItem != LogTab)
            return false;
        Modes.SelectedItem = CompareMode;
        if (CompareStart.Visibility != Visibility.Visible || Results.SelectedItem != ComparisonTab)
            return false;
        ImagePath.Clear();
        if (Coordinates() is not [0, 0, _, _])
            return false;
        ImagePath.Text = image;
        await LoadPreviewAsync();
        Modes.SelectedItem = SetupMode;
        if (SetupStart.Visibility != Visibility.Visible || ModelSettings.Visibility != Visibility.Collapsed)
            return false;
        Modes.SelectedItem = InspectMode;
        if (Results.SelectedItem != ResultTab || ReviewStart.Visibility != Visibility.Visible ||
            Preview.Source is null || Coordinates() is not [0, 0, _, _])
            return false;

        bool ClearsPrediction(Action edit)
        {
            DisplayPrediction("예측 클래스: 검증용 클래스");
            DisplayPrediction("모델의 관찰 설명: 검증용 설명");
            if (!Prediction.Text.EndsWith("검증용 클래스", StringComparison.Ordinal) || Observation.Text != "검증용 설명")
                return false;
            edit();
            return !receivedPrediction && !Prediction.Text.Contains("검증용 클래스") && Observation.Text != "검증용 설명";
        }

        foreach (var input in new[] { Classes, ReferencePath, BasePath, DataPath, OutputPath })
        {
            string original = input.Text;
            if (!ClearsPrediction(() => input.Text += "검증"))
                return false;
            input.Text = original;
        }
        foreach (var selector in new[] { Budget, Bits })
        {
            int original = selector.SelectedIndex;
            if (!ClearsPrediction(() => selector.SelectedIndex = original == 0 ? 1 : 0))
                return false;
            selector.SelectedIndex = original;
        }
        return ClearsPrediction(() => Explain.IsChecked = true) && ClearsPrediction(() => Explain.IsChecked = false) &&
               ClearsPrediction(Roi.Clear) && Coordinates() is null && Box.Visibility == Visibility.Collapsed &&
               Downloads.IsChecked == false;
    }
}
