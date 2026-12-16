using System.Text.Json;

namespace DeepStudio.App;

internal sealed partial class Workspace
{
    internal string DatasetTask => projectTask;
    internal string DatasetDigest => projectDigest;

    internal void AcceptDatasetRevision(JsonElement revision) => projectDigest = RequiredString(revision, "project_digest");

    internal async Task<string> DeleteDatasetClassAsync(string name, string previewDigest)
    {
        RequireDataset();
        var result = await RunWorkspaceJobAsync(new
        {
            kind = "delete_class", project_path = ProjectPath, project_digest = projectDigest,
            class_name = name, preview_digest = previewDigest, keep_drawings = true,
        }, "클래스 삭제 중", reloadProjectRevision: true);
        Status = "클래스 변경을 저장했습니다.";
        return RequiredString(result.Output, "archive");
    }

    internal async Task EditDatasetAsync(object edit)
    {
        RequireDataset();
        await RunWorkspaceJobAsync(new
        {
            kind = "dataset_edit", project_path = ProjectPath, project_digest = projectDigest, edit,
        }, "데이터셋 변경 중", reloadProjectRevision: true);
        Status = "데이터셋을 저장했습니다.";
    }

    private void RequireDataset()
    {
        if (string.IsNullOrWhiteSpace(ProjectPath))
            throw new InvalidOperationException("프로젝트를 먼저 여세요.");
    }
}
