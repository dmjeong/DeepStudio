using System.Text.Json;

namespace DeepStudio.App;

internal sealed partial class Workspace
{
    internal string DatasetTask => projectTask;
    internal string DatasetDigest => projectDigest;

    internal void AcceptDatasetRevision(JsonElement revision) => projectDigest = RequiredString(revision, "project_digest");

    internal async Task<string> DeleteDatasetClassAsync(string name, string previewDigest)
    {
        if (!CanEdit || string.IsNullOrWhiteSpace(ProjectPath))
            throw new InvalidOperationException("프로젝트를 열고 진행 중인 작업을 먼저 완료하세요.");
        busy = true;
        NotifyWorkflowOptions();
        try
        {
            BeginJob("클래스 삭제 중");
            var result = await Workflow.RunJobAsync(new
            {
                kind = "delete_class", project_path = ProjectPath, project_digest = projectDigest,
                class_name = name, preview_digest = previewDigest, keep_drawings = true,
            }, ReadEvent);
            AcceptDatasetRevision(await RequestAsync("project_open", new { path = ProjectPath }));
            JobProgress = 100;
            Status = "클래스 변경을 저장했습니다.";
            return RequiredString(result.Output, "archive");
        }
        finally
        {
            busy = false;
            NotifyWorkflowOptions();
        }
    }

    internal async Task EditDatasetAsync(object edit)
    {
        if (!CanEdit || string.IsNullOrWhiteSpace(ProjectPath))
            throw new InvalidOperationException("프로젝트를 열고 진행 중인 작업을 먼저 완료하세요.");
        busy = true;
        NotifyWorkflowOptions();
        try
        {
            BeginJob("데이터셋 변경 중");
            await Workflow.RunJobAsync(new
            {
                kind = "dataset_edit", project_path = ProjectPath, project_digest = projectDigest, edit,
            }, ReadEvent);
            AcceptDatasetRevision(await RequestAsync("project_open", new { path = ProjectPath }));
            JobProgress = 100;
            Status = "데이터셋을 저장했습니다.";
        }
        finally
        {
            busy = false;
            NotifyWorkflowOptions();
        }
    }
}
