using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace DeepStudio.App;

public partial class ReviewPage
{
    // Project-local input order is independent of the current result's sort, filters
    // and pages. A one-image or marked run only replaces its own result set.
    private sealed record InputFile(string Path, string? Hash = null)
    {
        public string Name => System.IO.Path.GetFileName(Path);
    }

    private InputFile[] inputs = [];
    private int[] resultToInput = [];
    private int previewRevision;
    private readonly SemaphoreSlim previewSlot = new(1);
    private bool selectingInputs;
    private bool ShowingInputs => InputPane.Visibility == Visibility.Visible;
    private int CurrentInput => ShowingInputs ? InputList.SelectedIndex :
        Rows.SelectedItem is Row row && (uint)row.Index < resultToInput.Length ? resultToInput[row.Index] : -1;

    private void SetInputs(InputFile[] files)
    {
        previewRevision++;
        inputs = files;
        resultToInput = [];
        selectingInputs = true;
        try
        {
            InputList.ItemsSource = files;
            InputList.SelectedIndex = files.Length == 0 ? -1 : 0;
        }
        finally { selectingInputs = false; }
        SetInputPane(files.Length > 0);
    }

    private void StageImages(string[] paths)
    {
        if (workspace?.CanEdit != true || paths.Length == 0) return;
        Activate();
        ClearReview();
        SetInputs(paths.Select(path => new InputFile(path)).ToArray());
    }

    private void SetInputPane(bool show)
    {
        int current = CurrentInput;
        InputPane.Visibility = show ? Visibility.Visible : Visibility.Collapsed;
        ResultsPane.Visibility = show ? Visibility.Collapsed : Visibility.Visible;
        BackToResults.Visibility = runId.Length != 0 ? Visibility.Visible : Visibility.Collapsed;
        ShowInputs.Content = show && runId.Length > 0 ? "결과 보기" : "목록 보기";
        if (show)
        {
            selectingInputs = true;
            try
            {
                if (current >= 0 && current < inputs.Length) InputList.SelectedIndex = current;
                else if (InputList.SelectedIndex < 0 && inputs.Length > 0) InputList.SelectedIndex = 0;
                if (InputList.SelectedItem is InputFile file) InputList.ScrollIntoView(file);
            }
            finally { selectingInputs = false; }
            _ = PreviewInputAsync();
        }
        else
        {
            previewRevision++;
            InputPreview.Source = null;
        }
        UpdateInputActions();
    }

    private void ToggleInputs(object sender, RoutedEventArgs e) => SetInputPane(!ShowingInputs);

    private void UpdateInputActions()
    {
        bool ready = inputs.Length > 0;
        InputCount.Text = ready ? $"02   검사 이미지  {inputs.Length:N0}장" : "02   검사 이미지";
        RunAll.Content = ready ? $"전체 추론 · {inputs.Length:N0}장" : "전체 추론";
        RunAll.IsEnabled = ready;
        RunCurrent.IsEnabled = CurrentInput >= 0;
        ShowInputs.IsEnabled = ready && runId.Length > 0;
        bool canUseMarks = marked.Count > 0 && resultToInput.Length > 0;
        RunMarked.Visibility = canUseMarks ? Visibility.Visible : Visibility.Collapsed;
        RunMarked.Content = $"체크한 {marked.Count:N0}장 추론";
        bool previous = runId.Length > 0 && (openedFromHistory ||
            !string.Equals(resultModel, selectedModel, StringComparison.OrdinalIgnoreCase));
        PreviousResultBanner.Visibility = previous ? Visibility.Visible : Visibility.Collapsed;
        PreviousResultLabel.Text = $"이전 결과 · {Path.GetFileName(resultModel)}    /    다음 추론 · {Model.Text}";
        PreviousResultLabel.ToolTip = resultModel;
    }

    private void PreviewInput(object sender, SelectionChangedEventArgs e)
    {
        if (!selectingInputs && ShowingInputs)
        {
            UpdateInputActions();
            _ = PreviewInputAsync();
        }
    }

    private async Task PreviewInputAsync()
    {
        int revision = ++previewRevision;
        InputPreview.Source = null;
        PreviewPixels.Text = "";
        PreviewNote.Text = "";
        if (InputList.SelectedItem is not InputFile file) return;
        PreviewName.Text = file.Name;
        PreviewName.ToolTip = file.Path;
        await previewSlot.WaitAsync();
        try
        {
            if (revision != previewRevision) return;
            var result = await Task.Run(() =>
            {
                // Close the file before returning so switching models never locks the image.
                using var stream = File.OpenRead(file.Path);
                var frame = BitmapFrame.Create(stream, BitmapCreateOptions.DelayCreation, BitmapCacheOption.None);
                int width = frame.PixelWidth, height = frame.PixelHeight;
                stream.Position = 0;
                var image = new BitmapImage();
                image.BeginInit();
                image.CacheOption = BitmapCacheOption.OnLoad;
                if (Math.Max(width, height) > 2048)
                {
                    if (width >= height) image.DecodePixelWidth = 2048;
                    else image.DecodePixelHeight = 2048;
                }
                image.StreamSource = stream;
                image.EndInit();
                image.Freeze();
                return (image, width, height);
            });
            if (revision != previewRevision) return;
            PreviewPixels.Text = $"{result.width} × {result.height} px";
            InputPreview.Source = result.image;
            RenderOptions.SetBitmapScalingMode(InputPreview, Math.Max(result.width, result.height) < 256
                ? BitmapScalingMode.NearestNeighbor : BitmapScalingMode.HighQuality);
            PreviewNote.Text = "추론 전 원본입니다. 전체 추론 또는 현재 1장을 누르세요.";
        }
        catch (Exception ex)
        {
            if (revision == previewRevision)
                PreviewNote.Text = $"원본을 표시할 수 없습니다. 파일을 다시 확인하세요. {ex.Message}";
        }
        finally { previewSlot.Release(); }
    }

    private void ReadRunInputs(JsonElement page)
    {
        if (!page.TryGetProperty("inputs", out var files) || files.ValueKind != JsonValueKind.Array)
            return;
        var snapshot = files.EnumerateArray()
            .Select(item => new InputFile(Text(item, "path"), Text(item, "sha256"))).ToArray();
        if (snapshot.Length == 0 || snapshot.Any(item => item.Path.Length == 0 || item.Hash?.Length != 64))
        {
            resultToInput = [];
            InputStatus.Text = "원본 기록이 불완전합니다. 이미지 파일을 다시 열어 주세요.";
            UpdateInputActions();
            return;
        }
        if (inputs.Length == 0) // Restored job or archived result
        {
            inputs = snapshot;
            resultToInput = Enumerable.Range(0, inputs.Length).ToArray();
        }
        else
        {
            if (resultToInput.Length != snapshot.Length)
                throw new InvalidDataException("추론 입력 목록과 결과의 개수가 다릅니다.");
            for (int i = 0; i < snapshot.Length; i++)
                inputs[resultToInput[i]] = snapshot[i];
        }
        InputList.ItemsSource = null;
        InputList.ItemsSource = inputs;
        UpdateInputActions();
    }

    private async void RunAllClicked(object sender, RoutedEventArgs e) => await RunLoadedAsync();
    private async void RunCurrentClicked(object sender, RoutedEventArgs e) => await RecheckAsync();
    private async void RunMarkedClicked(object sender, RoutedEventArgs e) => await RunMarkedAsync();

    internal Task RunLoadedAsync() => RunInputsAsync(Enumerable.Range(0, inputs.Length).ToArray());

    internal Task RecheckAsync() => RunInputsAsync(CurrentInput >= 0 ? [CurrentInput] : []);

    private Task RunMarkedAsync() => RunInputsAsync(marked.Where(index => (uint)index < resultToInput.Length)
        .Select(index => resultToInput[index]).Order().ToArray());

    private async Task RunInputsAsync(int[] positions)
    {
        if (workspace is null || !workspace.CanEdit || !Viewport.IsEnabled) return;
        Activate();
        if (positions.Length == 0 || positions.Any(i => (uint)i >= inputs.Length))
        {
            InputStatus.Text = "검사할 원본 이미지를 선택하세요.";
            return;
        }
        int focus = Math.Max(0, Array.IndexOf(positions, CurrentInput));
        var batch = positions.Select(index => inputs[index]).ToArray();
        await InspectAsync(batch, positions, focus);
    }
}
