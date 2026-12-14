using System.Windows;

namespace DeepStudio.App;

public partial class VlmPage
{
    internal int ModelCount => Model.Items.Count;

    internal async Task<bool> VerifyPreviewAsync(string image)
    {
        ImagePath.Text = image;
        await LoadPreviewAsync();
        if (currentPath != image || Preview.Source is null || imageWidth <= 0 || imageHeight <= 0 ||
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
        Modes.SelectedItem = SetupMode;
        if (SetupStart.Visibility != Visibility.Visible || ModelSettings.Visibility != Visibility.Collapsed)
            return false;
        Modes.SelectedItem = InspectMode;
        if (Results.SelectedItem != ResultTab || ReviewStart.Visibility != Visibility.Visible ||
            Preview.Source is null || Coordinates() is not [0, 0, _, _])
            return false;

        DisplayPrediction("예측 클래스: 검증용 클래스");
        DisplayPrediction("모델의 관찰 설명: 검증용 설명");
        if (!Prediction.Text.EndsWith("검증용 클래스", StringComparison.Ordinal) || Observation.Text != "검증용 설명")
            return false;
        Roi.Clear();
        return Coordinates() is null && Box.Visibility == Visibility.Collapsed &&
               Observation.Text != "검증용 설명" && Downloads.IsChecked == false;
    }
}
