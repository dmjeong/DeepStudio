using System.Globalization;
using System.Text.Json;
using System.Windows;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private sealed record OrphanMask(string Name, string Path);

    private void UpdateOrphans(JsonElement rows, string split)
    {
        var orphans = rows.EnumerateArray().Where(row => Text(row, "split") == split)
            .Select(row => new OrphanMask(Text(row, "name"), Text(row, "path"))).ToArray();
        OrphanMasks.ItemsSource = orphans;
        OrphanMasks.SelectedIndex = orphans.Length == 0 ? -1 : 0;
        OrphanPanel.Visibility = orphans.Length == 0 ? Visibility.Collapsed : Visibility.Visible;
    }

    private void UpdateDatasetManagementControls(bool ready)
    {
        if (DatasetManagement is null)
            return;
        DatasetManagement.IsEnabled = !string.IsNullOrWhiteSpace(loadedProject);
        ClassManagement.Visibility = datasetTask is "classify" or "detect" or "segment" or "obb"
            ? Visibility.Visible : Visibility.Collapsed;
        RenameImageButton.IsEnabled = !loading && !WorkspaceBusy() && loadedImage is not null;
        RelinkMaskButton.IsEnabled = ready && loadedImage is not null;
        AddClassButton.IsEnabled = ready;
        RenameClassButton.IsEnabled = ready && Classes.Items.Count > 0;
        DeleteClassButton.IsEnabled = ready && Classes.Items.Count > 0;
    }

    private async void RenameImage(object sender, RoutedEventArgs e)
    {
        if (!RenameImageButton.IsEnabled || loadedImage is not { } image || !CanLeaveImage())
            return;
        string name = ImageName.Text.Trim();
        if (string.IsNullOrWhiteSpace(name))
        {
            Note.Text = "새 원본 이름을 입력하세요.";
            return;
        }
        await ApplyManagementAsync("dataset_image_rename",
            new { project_path = loadedProject, project_digest = workspace?.DatasetDigest,
                  split = loadedSplit, path = image.Path, new_stem = name },
            "같은 이름으로 연결된 원본과 정답을 변경했습니다.");
    }

    private async void RelinkMask(object sender, RoutedEventArgs e)
        => await RelinkMaskAsync();

    private async Task RelinkMaskAsync()
    {
        if (!RelinkMaskButton.IsEnabled || loadedImage is not { } image ||
            OrphanMasks.SelectedItem is not OrphanMask orphan || !CanLeaveImage())
            return;
        await ApplyManagementAsync("dataset_relink_mask",
            new { project_path = loadedProject, project_digest = workspace?.DatasetDigest,
                  split = loadedSplit, path = image.Path, mask_path = orphan.Path },
            "마스크를 선택한 원본에 연결했습니다.");
    }

    private async void AddClass(object sender, RoutedEventArgs e)
    {
        if (!AddClassButton.IsEnabled || !CanLeaveImage())
            return;
        string name = NewClassName.Text.Trim();
        if (name.Length == 0)
        {
            Note.Text = "새 클래스 이름을 입력하세요.";
            return;
        }
        await ApplyManagementAsync("dataset_class_add",
            new { project_path = loadedProject, project_digest = workspace?.DatasetDigest, class_name = name },
            $"'{name}' 클래스를 추가했습니다.");
    }

    private async void RenameClass(object sender, RoutedEventArgs e)
    {
        if (!RenameClassButton.IsEnabled || Classes.SelectedItem is not Label label || !CanLeaveImage())
            return;
        string name = NewClassName.Text.Trim();
        if (name.Length == 0)
        {
            Note.Text = "변경할 클래스 이름을 입력하세요.";
            return;
        }
        await ApplyDatasetEditAsync(new { action = "rename_class", source_class = label.Name, new_name = name },
            $"'{label.Name}' 클래스 이름을 '{name}'(으)로 변경했습니다.");
    }

    private async void DeleteClass(object sender, RoutedEventArgs e)
    {
        if (workspace is null || !DeleteClassButton.IsEnabled || Classes.SelectedItem is not Label label || !CanLeaveImage())
            return;
        SetLoading(true);
        try
        {
            var preview = await workspace.RequestAsync("dataset_class_delete_preview", new
            {
                project_path = loadedProject, project_digest = workspace.DatasetDigest, class_name = label.Name,
            });
            string message = string.Create(CultureInfo.CurrentCulture,
                $"'{label.Name}' 클래스를 삭제하시겠습니까?\n\n원본 사진 {preview.GetProperty("image_count").GetInt64():N0}장 이동 · 객체 라벨 {preview.GetProperty("removed_annotations").GetInt64():N0}개 제거 · 마스크 픽셀 {preview.GetProperty("removed_pixels").GetInt64():N0}개를 배경으로 변경\n\n기존 데이터는 복구 폴더에 보존됩니다.");
            if (MessageBox.Show(Window.GetWindow(this), message, "클래스 삭제", MessageBoxButton.YesNo,
                MessageBoxImage.Warning, MessageBoxResult.No) != MessageBoxResult.Yes)
                return;
            string archive = await workspace.DeleteDatasetClassAsync(label.Name, Text(preview, "preview_digest"));
            await RefreshAfterManagementAsync($"클래스를 삭제했습니다. 백업 {archive}");
        }
        catch (Exception error) { Note.Text = error.Message; }
        finally { SetLoading(false); }
    }

    private async Task ApplyManagementAsync(string command, object payload, string confirmation)
    {
        if (workspace is null || loading || WorkspaceBusy())
            return;
        SetLoading(true);
        try
        {
            var reply = await workspace.RequestAsync(command, payload);
            workspace.AcceptDatasetRevision(reply);
            await RefreshAfterManagementAsync(confirmation);
        }
        catch (Exception error) { Note.Text = error.Message; }
        finally { SetLoading(false); }
    }

    private async Task RefreshAfterManagementAsync(string message)
    {
        SetLoading(false);
        await ReadImagesAsync(false);
        NewClassName.Clear();
        Note.Text = message;
    }

    internal async Task VerifyRelinkAndReviewAsync()
    {
        await ActivateAsync();
        await ReadImagesAsync(false); // The smoke fixture was added after project creation.
        if (ImageSource.Source is null || mask is not null || !RelinkMaskButton.IsEnabled ||
            !IsManaging || OrphanMasks.Items.Count != 1 || ReviewButton.IsEnabled)
            throw new System.IO.InvalidDataException($"이름을 바꾼 원본의 정답 연결을 시작할 수 없습니다. {Note.Text}");
        await RelinkMaskAsync();
        if (mask is null || !mask.Pixels.Span.Contains((byte)1) || OrphanMasks.Items.Count != 0)
            throw new System.IO.InvalidDataException($"연결한 마스크가 열리지 않습니다. {Note.Text}");
        LabelTab.IsChecked = true;
        annotationFilter = "needs_review";
        AnnotationFilter.SelectedValue = annotationFilter;
        await ReadImagesAsync(false);
        if (source.Count != 1 || !await SaveAnnotationAsync(reviewed: true) || source.Count != 0 ||
            ImageSource.Source is not null || loadedImage is not null || ReviewButton.IsEnabled)
            throw new System.IO.InvalidDataException($"마지막 검수 완료 후 필터와 화면이 다릅니다. {Note.Text}");

        annotationFilter = "reviewed";
        AnnotationFilter.SelectedValue = annotationFilter;
        await ReadImagesAsync(false);
        var ids = MaskObjectsList.Items.OfType<MaskObject>().Select(item => item.Id).ToArray();
        if (source.Count != 1 || loadedImage is not { Reviewed: true } reviewed ||
            !await SaveMaskObjectFlagAsync(reviewed, ids, "hidden", true) || source.Count != 0 ||
            ImageSource.Source is not null || loadedImage is not null || ReviewButton.IsEnabled)
            throw new System.IO.InvalidDataException($"객체 변경 후 검수 완료 필터와 화면이 다릅니다. {Note.Text}");
    }
}
