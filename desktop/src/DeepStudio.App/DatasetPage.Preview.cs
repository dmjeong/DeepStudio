using System.Windows.Media;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private readonly SemaphoreSlim filePreviewSlot = new(1, 1);
    private int filePreviewRevision;
    private DatasetImage? previewFile;
    private Task filePreviewReady = Task.CompletedTask;

    private DatasetImage? LastSelectedFile => Files.SelectedItems.Count == 0 ? null : Files.SelectedItems[^1] as DatasetImage;

    private void RefreshFilePreview()
    {
        var file = IsManaging && PreviewPanel.IsVisible ? LastSelectedFile : null;
        if (ReferenceEquals(previewFile, file) && file is not null) return;
        previewFile = file;
        int revision = ++filePreviewRevision;
        ExplorerPreview.Source = null;
        PreviewDimensions.Text = "";
        PreviewFileName.Text = file?.Name ?? "";
        PreviewFileName.ToolTip = file?.Path;
        PreviewDetails.Text = file is null ? "" : $"{file.ClassDisplay}   ·   {file.Status}   ·   {file.SizeText}";
        PreviewPlaceholder.Text = file is null ? "미리 볼 파일을 선택하세요." : "불러오는 중…";
        filePreviewReady = file is null ? Task.CompletedTask : LoadPreviewAsync(file, revision);
    }

    internal async Task VerifyFilePreviewAsync()
    {
        if (source.Count < 2) throw new System.IO.InvalidDataException("미리보기 전환 시험에 필요한 이미지가 없습니다.");
        Files.SelectedItem = source[1];
        Files.SelectedItem = source[0];
        await filePreviewReady;
        if (ExplorerPreview.Source is null || previewFile != source[0] || PreviewFileName.Text != source[0].Name ||
            PreviewDimensions.Text.Length == 0 || ImageSource.Source is not null || loadedImage is not null)
            throw new System.IO.InvalidDataException($"현재 파일의 미리보기가 없습니다. {PreviewDetails.Text}");
        using (System.IO.File.Open(source[0].Path, System.IO.FileMode.Open, System.IO.FileAccess.Read, System.IO.FileShare.None)) { }
        Files.UnselectAll();
        if (ExplorerPreview.Source is not null)
            throw new System.IO.InvalidDataException("선택을 해제해도 미리보기가 남아 있습니다.");
        Files.SelectedItem = source[0];
        await filePreviewReady;
    }

    private async Task LoadPreviewAsync(DatasetImage file, int revision)
    {
        // Coalesce rapid keyboard navigation. A completion for a previous row must never overwrite the current one.
        await Task.Delay(70);
        if (revision != filePreviewRevision) return;
        await filePreviewSlot.WaitAsync();
        try
        {
            if (revision != filePreviewRevision) return;
            var thumbnail = await Task.Run(() => ImageThumbnail.Read(file.Path, 1024));
            if (revision != filePreviewRevision) return;
            ExplorerPreview.Source = thumbnail.Image;
            PreviewDimensions.Text = $"{thumbnail.Width} × {thumbnail.Height} px";
            PreviewPlaceholder.Text = "";
            RenderOptions.SetBitmapScalingMode(ExplorerPreview, Math.Max(thumbnail.Width, thumbnail.Height) < 256
                ? BitmapScalingMode.NearestNeighbor : BitmapScalingMode.HighQuality);
        }
        catch (Exception error)
        {
            if (revision == filePreviewRevision)
            {
                PreviewPlaceholder.Text = "미리보기를 열 수 없습니다.";
                PreviewDetails.Text = error.Message;
            }
        }
        finally { filePreviewSlot.Release(); }
    }
}
