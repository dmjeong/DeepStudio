using System.Text.Json;

namespace DeepStudio.App;

internal sealed partial class Workspace
{
    internal string DatasetTask => projectTask;
    internal string DatasetDigest => projectDigest;

    internal void AcceptDatasetRevision(JsonElement revision) => projectDigest = RequiredString(revision, "project_digest");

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
