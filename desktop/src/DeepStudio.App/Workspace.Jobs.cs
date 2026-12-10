using System.Text.Json;

namespace DeepStudio.App;

internal sealed partial class Workspace
{
    internal async Task<StudioJobResult> RunWorkspaceJobAsync(object options, string activity, Action<JsonElement>? onEvent = null)
    {
        if (!CanEdit)
            throw new InvalidOperationException("진행 중인 작업을 먼저 완료하세요.");
        busy = true;
        NotifyWorkflowOptions();
        try
        {
            BeginJob(activity);
            var result = await Workflow.RunJobAsync(options, item =>
            {
                ReadEvent(item);
                onEvent?.Invoke(item);
            });
            JobProgress = 100;
            Status = "작업을 완료했습니다.";
            return result;
        }
        catch (Exception error)
        {
            Status = error.Message;
            throw;
        }
        finally
        {
            busy = false;
            NotifyWorkflowOptions();
        }
    }
}
