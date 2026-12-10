namespace DeepStudio.App;

internal sealed partial class Workspace
{
    public bool CanCopyProject => CanEdit && ProjectPath.Length > 0;
    public bool CanCancelProjectCopy => copyingProject && CanCancel;
    private bool copyingProject;

    internal async Task<bool> CopyProjectAsync(string destination)
    {
        bool opened = false;
        await RunAsync(async () =>
        {
            copyingProject = true;
            try
            {
                BeginJob("프로젝트와 데이터셋을 복사하는 중");
                var copy = await Workflow.RunJobAsync(new
                {
                    kind = "project_copy", project_path = ProjectPath, project_digest = projectDigest, destination,
                }, ReadEvent);
                string path = RequiredString(copy.Output, "project_path");
                DisplayProject(await RequestAsync("project_open", new { path }));
                Status = $"복사본을 열었습니다. {path}";
                opened = true;
            }
            finally
            {
                copyingProject = false;
                PropertyChanged?.Invoke(this, new(nameof(CanCancelProjectCopy)));
            }
        });
        return opened;
    }
}
