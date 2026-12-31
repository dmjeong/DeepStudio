using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ModelAnalysisPage
{
    private bool experimentBusy, experimentStop;
    private static object Identifier(Key key) => new { job_id = key.Job, run_id = key.Id };

    internal Task CloneSelectionAsync() => RunExperimentAsync("clone");

    private async void Replay(object sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: string action }) await RunExperimentAsync(action);
    }

    private async void CancelExperiment(object sender, RoutedEventArgs e)
    {
        experimentStop = true;
        if (workspace?.CanCancel == true)
            try { await workspace.CancelAsync(); }
            catch (Exception ex) { ExperimentStatus.Text = ex.Message; }
    }

    private async void Evaluate(object sender, RoutedEventArgs e)
    {
        string? deployment = null, key = null;
        if (sender is Button { Tag: "deployment" })
        {
            var model = new OpenFileDialog { Title = "비교할 배포 모델", Filter = "배포 모델|*.json;*.onnx;*.dvsenc" };
            if (model.ShowDialog(Window.GetWindow(this)) != true) return;
            deployment = model.FileName;
            if (deployment.EndsWith(".dvsenc", StringComparison.OrdinalIgnoreCase))
            {
                var picker = new OpenFileDialog { Title = "암호화 모델의 키", Filter = "모델 키|*.key" };
                if (picker.ShowDialog(Window.GetWindow(this)) != true) return;
                key = picker.FileName;
            }
        }
        await RunExperimentAsync("evaluate", deployment, key);
    }

    private async Task RunExperimentAsync(string action, string? deployment = null, string? keyPath = null)
    {
        if (workspace?.CanEdit != true || comparison is null || selected.Count == 0 || experimentBusy) return;
        var reference = selected[Baseline];
        var ids = new[] { reference }.Concat(selected.Where(x => x != reference)).Select(r => Identifier(r.Key)).ToArray();
        string prompt = action switch
        {
            "loss" => "기본 분할 모델의 CE와 CE+Dice를 시드 17, 29, 43으로 총 여섯 번 학습합니다.\n두 설정 모두 mIoU 기준, 조기 종료 해제, 데이터 로더 작업자 0명으로 맞춥니다. 완료 후 test 폴더로 비교합니다.",
            "clone" => "같은 초기 설정과 난수 시드로 처음부터 학습합니다. 장치와 라이브러리에 따라 결과가 달라질 수 있습니다.",
            "resume" => "Last에 저장된 모델·옵티마이저·난수 상태로 남은 에폭을 실행합니다. 데이터 로더 작업자의 개별 상태는 복원하지 않습니다.",
            _ => $"선택한 Best {ids.Length}개{(deployment is null ? "" : "와 배포 모델")}를 test 폴더에 실행하고 원본·판정 썸네일과 결과를 프로젝트에 남깁니다."
        };
        if (MessageBox.Show(Window.GetWindow(this), $"{reference.Model} · {reference.Key.Id}\n\n{prompt}\n\n신뢰할 수 있는 프로젝트와 가중치인지 확인하세요. 계속하시겠습니까?",
                "실험 실행", MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK) return;
        experimentBusy = true;
        experimentStop = false;
        UpdateAvailability();
        string owner = project, group = Guid.NewGuid().ToString("N");
        var output = new List<object>();
        string? report = null;
        try
        {
            int count = action == "evaluate" ? 0 : action == "loss" ? 6 : 1;
            int[] seeds = [17, 29, 43];
            for (int i = 0; i < count; ++i)
            {
                if (experimentStop || workspace.ProjectPath != owner) throw new OperationCanceledException();
                int seed = seeds[i / 2];
                string loss = i % 2 == 0 ? "ce" : "ce_dice";
                string step = count == 1 ? reference.Model : $"{i + 1}/6 · {loss} · 시드 {seed}";
                ExperimentStatus.Text = step;
                var result = await workspace.RunWorkspaceJobAsync(new
                {
                    kind = "train", project_path = owner, project_digest = workspace.DatasetDigest,
                    replay = new { action, source = Identifier(reference.Key), group, seed, loss }
                }, step, reloadProjectRevision: true);
                JsonElement run = result.Output.GetProperty("runs")[0];
                output.Add(new { run_id = Text(run, "run_id"), job_id = result.Id });
                ExperimentStatus.Text = $"{step} 완료 · {Text(run, "run_id")}";
            }
            if (action is "loss" or "evaluate")
            {
                if (experimentStop || workspace.ProjectPath != owner) throw new OperationCanceledException();
                ExperimentStatus.Text = "시험셋을 읽고 있습니다.";
                var result = await workspace.RunWorkspaceJobAsync(new
                {
                    kind = "experiment_evaluate", project_path = owner, project_digest = workspace.DatasetDigest,
                    selected = count == 6 ? output.ToArray() : ids, deployment, key_path = keyPath, threads = 4
                }, "동일 시험셋 재평가");
                report = Text(result.Output, "report");
                ExperimentStatus.Text = "시험 완료 · " + Text(result.Output, "id");
            }
        }
        catch (OperationCanceledException) { ExperimentStatus.Text = $"중단했습니다. 완료된 학습 {output.Count}회는 보존됩니다."; }
        catch (Exception ex) { ExperimentStatus.Text = ex.Message; }
        finally
        {
            experimentBusy = false;
            UpdateAvailability();
            if (workspace.ProjectPath == owner && action != "evaluate") await ActivateAsync();
            Note.Text = ExperimentStatus.Text;
        }
        if (report is not null && workspace.ProjectPath == owner) ShowEvaluation(report);
    }

    private void OpenEvaluation(object sender, RoutedEventArgs e)
    {
        var picker = new OpenFileDialog
        {
            Title = "이전 재평가 결과", Filter = "평가 결과|summary.json",
            InitialDirectory = Path.Combine(Path.GetDirectoryName(project)!, "training_logs", Path.GetFileName(project), "evaluations")
        };
        if (picker.ShowDialog(Window.GetWindow(this)) == true) ShowEvaluation(picker.FileName);
    }

    private void ShowEvaluation(string path)
    {
        try { new ExperimentResultWindow(path) { Owner = Window.GetWindow(this) }.ShowDialog(); }
        catch (Exception ex) { ExperimentStatus.Text = ex.Message; }
    }
}
