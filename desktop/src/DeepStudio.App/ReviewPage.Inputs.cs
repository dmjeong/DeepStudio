using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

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
    private sealed record InputKey(string Path, long Bytes, DateTime Modified);
    private readonly SelectionPreviewCache<InputKey, ImageThumbnail> inputFrames = new();
    private int previousInputPosition = -1;
    private bool selectingInputs;
    private bool ShowingInputs => InputPane.Visibility == Visibility.Visible;
    private int CurrentInput => ShowingInputs ? InputList.SelectedIndex :
        Rows.SelectedItem is Row row && (uint)row.Index < resultToInput.Length ? resultToInput[row.Index] : -1;

    private void SetInputs(InputFile[] files)
    {
        previewRevision++;
        inputFrames.Clear();
        previousInputPosition = -1;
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
        PreviewName.Text = "";
        PreviewName.ToolTip = null;
        if (InputList.SelectedItem is not InputFile file) return;
        PreviewName.Text = file.Name;
        PreviewName.ToolTip = file.Path;
        bool Current() => revision == previewRevision && ShowingInputs && ReferenceEquals(file, InputList.SelectedItem);
        try
        {
            var result = await GetInputAsync(file, Current);
            if (result is null || !Current()) return;
            PreviewPixels.Text = $"{result.Width} × {result.Height} px";
            InputPreview.Source = result.Image;
            RenderOptions.SetBitmapScalingMode(InputPreview, Math.Max(result.Width, result.Height) < 256
                ? BitmapScalingMode.NearestNeighbor : BitmapScalingMode.HighQuality);
            PreviewNote.Text = "추론 전 원본입니다. 전체 추론 또는 현재 1장을 누르세요.";
            _ = PrefetchInputAsync(revision, InputList.SelectedIndex);
        }
        catch (Exception ex)
        {
            if (Current()) PreviewNote.Text = $"원본을 표시할 수 없습니다. 파일을 다시 확인하세요. {ex.Message}";
        }
    }

    private async Task<ImageThumbnail?> GetInputAsync(InputFile file, Func<bool> wanted)
    {
        // Also check files on network drives off the UI thread. A changed or deleted
        // original must never be replaced by the preview from an earlier selection.
        InputKey Stamp()
        {
            var info = new FileInfo(file.Path);
            return new(file.Path, info.Length, info.LastWriteTimeUtc);
        }
        var key = await Task.Run(Stamp);
        return await inputFrames.GetAsync(key, wanted, () => Task.Run(() =>
        {
            var result = ImageThumbnail.Read(file.Path, 2048);
            if (Stamp() != key) throw new IOException("미리보기를 읽는 중 원본이 변경됐습니다.");
            return result;
        }));
    }

    private async Task PrefetchInputAsync(int revision, int position)
    {
        int next = position + (position < previousInputPosition ? -1 : 1);
        previousInputPosition = position;
        bool Wanted() => revision == previewRevision && InputPane.IsVisible && InputList.SelectedIndex == position;
        await Task.Delay(100);
        if (!Wanted() || (uint)next >= inputs.Length) return;
        try { await GetInputAsync(inputs[next], Wanted); }
        catch (Exception error) { System.Diagnostics.Trace.WriteLine(error.Message); }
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
        inputFrames.Clear();
        previousInputPosition = -1;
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
