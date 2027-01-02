using System.IO;
using System.Windows;
using DeepStudio.EngineClient;

namespace DeepStudio.App;

public partial class ApplicationHost : Application
{
    protected override async void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        DialogSizing.Register();
        bool smoke = e.Args is ["--smoke-test"] or ["--smoke-test-e2e", _];
        try
        {
            if (smoke)
            {
                await RunSmokeAsync(e.Args);
                Shutdown(0);
                return;
            }

            await StartInteractiveAsync(e.Args);
            Shutdown();
        }
        catch (Exception error)
        {
            if (smoke)
                WriteSmokeLog(error.ToString());
            else
                MessageBox.Show(error.Message, "DeepStudio", MessageBoxButton.OK, MessageBoxImage.Error);
            Shutdown(1);
        }
    }

    private async Task StartInteractiveAsync(string[] args)
    {
        var engine = EngineEnvironment.Locate();
        string? selected = null;
        if (args is ["--repair"])
        {
            if (engine.IsInstalled)
                new RuntimeSetupWindow(engine, "검사와 복구는 기존 프로젝트를 변경하지 않습니다.", repairOnly: true).ShowDialog();
            else
            {
                var choose = new PythonSetupWindow(engine, "개발 환경 설정입니다. 설치판은 시작 메뉴의 DeepStudio Repair를 사용하세요.");
                if (choose.ShowDialog() == true && choose.SelectedPython is { } candidate)
                    engine.Remember(await engine.FindPythonAsync(candidate));
            }
            return;
        }
        if (engine.IsInstalled)
        {
            var startup = new RuntimeSetupWindow(engine);
            if (startup.ShowDialog() != true) return;
            selected = startup.SelectedPython;
        }
        while (true)
        {
            string error;
            try
            {
                string python = engine.IsInstalled && selected is not null ? selected : await engine.FindPythonAsync(selected);
                await using var session = EngineConnection.Start(python, engine.Root, engine.StateDirectory);
                var workspace = new Workspace(session);
                var window = new MainWindow(workspace);
                MainWindow = window;
                var closed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                window.Closed += (_, _) => closed.TrySetResult();
                window.Show();
                await workspace.ConnectAsync();
                if (closed.Task.IsCompleted) return;
                if (workspace.Connected)
                {
                    if (!engine.IsInstalled && selected is not null)
                    {
                        try { engine.Remember(python); }
                        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                        {
                            MessageBox.Show(window, "이번 실행은 연결됐지만 Python 경로를 저장하지 못했습니다.\n" + ex.Message,
                                "DeepStudio", MessageBoxButton.OK, MessageBoxImage.Warning);
                        }
                    }
                    if (args is [var input] && Path.IsPathFullyQualified(input) &&
                        string.Equals(Path.GetExtension(input), ".dvproj", StringComparison.OrdinalIgnoreCase))
                        await workspace.OpenProjectAsync(input);
                    await closed.Task;
                    return;
                }
                error = $"{python}\n{workspace.Status}";
                window.Close();
            }
            catch (Exception ex) when (ex is IOException or System.ComponentModel.Win32Exception)
            {
                error = ex.Message;
            }
            if (engine.IsInstalled)
            {
                var repair = new RuntimeSetupWindow(engine, "ENV-01 · 엔진 연결 실패\n" + error);
                if (repair.ShowDialog() != true) return;
                selected = repair.SelectedPython;
                continue;
            }
            var dialog = new PythonSetupWindow(engine, error);
            if (dialog.ShowDialog() != true) return;
            selected = dialog.SelectedPython;
        }
    }

    private static async Task RunSmokeAsync(string[] args)
    {
        DialogSizing.VerifyGeometry();
        var settings = EngineEnvironment.Locate();
        if (settings.IsInstalled && args is ["--smoke-test-e2e", var installedTestRoot])
        {
            await RuntimeSetupWindow.VerifyRecoveryAsync(settings, installedTestRoot);
            WriteSmokeLog("WPF recovery: missing Python detected; installed optimizer and runtime bridge passed");
        }
        string python = await settings.FindPythonAsync();
        WriteSmokeLog("Python executable: " + python);
        await using var session = EngineConnection.Start(python, settings.Root, settings.StateDirectory);
        var workspace = new Workspace(session);
        var window = new MainWindow(workspace, smokeTest: true);
        if (args is ["--smoke-test-e2e", _])
            window.PrepareSmokeCaptures();
        window.Show();
        await workspace.ConnectAsync();
        Require(workspace.Connected && workspace.Models.Any(item => item.Id == "unet_lite"), workspace);
        WriteSmokeLog($"WPF engine connected; {workspace.Models.Count} models; {workspace.VersionLabel}");

        if (args is ["--smoke-test-e2e", var root])
        {
            var project = Path.Combine(root, "project");
            await workspace.CreateSegmentationAsync(project, "분할 검사", ["background", "crack"]);
            Require(File.Exists(workspace.ProjectPath) && workspace.CanTrain, workspace);
            await window.CaptureSmokePageAsync(SmokePage.Project);

            var data = Path.Combine(root, "fixture", "data");
            foreach (var source in Directory.EnumerateFiles(data, "*.png", SearchOption.AllDirectories))
            {
                var destination = Path.Combine(project, "data", Path.GetRelativePath(data, source));
                File.Copy(source, destination);
            }

            string import = Path.Combine(data, "images", "val", "0.png");
            await workspace.EditDatasetAsync(new { action = "import", target_split = "test", paths = new[] { import } });
            Require(File.Exists(Path.Combine(project, "data", "images", "test", "0.png")), workspace);
            await window.VerifyDatasetEditorAsync();
            DatasetPage.VerifyShortcutConfiguration();
            BrushPreviewView.VerifyFootprints();
            await window.CaptureSmokePageAsync(SmokePage.Dataset);
            WriteSmokeLog("WPF mask editor: original-size paint, erase, undo/redo, draft restore and exact canonical reopen");
            await window.VerifyTrainingFormAsync();
            WriteSmokeLog("WPF training form: SAM2 size and crop constraints, U-Net Lite scratch/transfer/resume capabilities");
            // Exercise the real loss curve with multiple epochs in the Windows capture run.
            int epochs = string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("DEEPSTUDIO_SMOKE_SCREENSHOTS")) ? 1 : 8;
            await window.TrainFromFormForSmokeAsync(epochs);
            Require(File.Exists(workspace.CheckpointPath) && workspace.Training.BestEpoch is int best && best > 0 && best <= epochs &&
                workspace.Best.StartsWith($"Best epoch {best} · ", StringComparison.Ordinal), workspace);
            Require(workspace.Training.Latest is { Seconds: > 0, Elapsed: > 0, LearningRate: > 0, TrainLoss: not null, ValLoss: not null } last &&
                last.Epoch == epochs && workspace.Training.Epochs.Count == epochs && workspace.Training.BestMetrics.Any(row => row.Name == "mIoU") &&
                workspace.Training.BestValidation.Any(row => row.Name == "crack"), workspace);
            await window.CaptureSmokePageAsync(SmokePage.Training);
            WriteSmokeLog("WPF live training dashboard: epoch duration, learning rate, losses and persisted Best metrics");
            await workspace.TrainSegmentationAsync(new(1, 2, 48, "cpu", false));
            await window.Analysis.VerifyHistoryAsync(Path.Combine(project, "training-history.csv"));
            WriteSmokeLog("WPF training analysis: two runs, epoch curves, archived logs and statistics CSV");
            await workspace.InferSegmentationAsync(Path.Combine(project, "data", "images", "val", "0.png"));
            Require(File.Exists(workspace.PreviewPath) && workspace.InferenceSummary.Length > 0, workspace);

            string[] reviewImages = [Path.Combine(project, "data", "images", "val", "0.png"),
                                     Path.Combine(project, "data", "images", "val", "1.png")];
            var cropFile = Path.Combine(project, "검사 영역.json");
            CenterCropManifest.Parse("51", "37", 64, 48).Save(cropFile);
            var roiProbe = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "infer", project_path = workspace.ProjectPath, weights = workspace.CheckpointPath,
                images = new[] { reviewImages[0] }, device = "cpu", threads = 1,
                crop_mode = "json", crop_json = cropFile,
            }, "중앙 ROI 검증");
            var roi = roiProbe.Output.GetProperty("input_region").GetProperty("center_crop");
            Require(roi.GetProperty("width").GetInt32() == 51 && roi.GetProperty("height").GetInt32() == 37, workspace);
            WriteSmokeLog("WPF-authored center ROI read by the production Python inference path");
            await window.VerifyReviewAsync(reviewImages);
            Require(Directory.EnumerateDirectories(Path.Combine(project, "inference-runs")).Any(), workspace);
            await window.CaptureSmokePageAsync(SmokePage.Inference);
            WriteSmokeLog("WPF batch inference: two images, truth navigation, empty search, class rules, project-owned archive");

            var exports = Path.Combine(project, "exports");
            var onnx = Path.Combine(exports, "model.onnx");
            await workspace.ExportSegmentationAsync(onnx, null);
            Require(workspace.ExportPath == onnx && File.Exists(onnx), workspace);
            await window.CaptureSmokePageAsync(SmokePage.Export);

            var compare = new BenchmarkWindow(workspace) { Owner = window };
            compare.Show();
            await compare.VerifyAsync(Path.Combine(project, "data", "images", "val"), Path.Combine(project, "data", "masks", "val"));
            compare.Close();
            WriteSmokeLog("WPF precision comparison: ORT FP32 and saved HTML report");

            var key = Path.Combine(exports, "model.key");
            var encrypted = Path.Combine(exports, "model.dvsenc");
            await workspace.CreateKeyAsync(key);
            Require(File.Exists(key) && new FileInfo(key).Length == 32, workspace);
            var alternate = Path.Combine(project, "선택한 체크포인트.pth");
            File.Copy(workspace.CheckpointPath, alternate);
            workspace.SetExportCheckpoint(alternate);
            await workspace.ExportSegmentationAsync(encrypted, key);
            Require(workspace.ExportPath == encrypted && File.Exists(encrypted), workspace);
            workspace.SetExportCheckpoint(null);
            Require(workspace.ExportCheckpointPath == workspace.CheckpointPath, workspace);
            WriteSmokeLog("WPF U-Net Lite: Best, inference, verified ONNX and encrypted model from selected checkpoint");
            Require(await window.VerifyAdditionalPagesAsync(reviewImages, encrypted, key), workspace);
            WriteSmokeLog("WPF reuse: reopened PT inputs, switched to encrypted ORT, recovered after missing key, reran marked/current/full without a picker");
            await window.CaptureSmokePageAsync(SmokePage.Generation);
            await window.CaptureSmokePageAsync(SmokePage.Models);
            await window.CaptureSmokePageAsync(SmokePage.Vlm);
            window.Align.Verify(Path.Combine(project, "point-smoke"));
            await window.CaptureSmokePageAsync(SmokePage.Alignment, "25-alignment.png");
            var saved = await workspace.RequestAsync("inference_runs", new { project_path = workspace.ProjectPath });
            var runIds = saved.GetProperty("runs").EnumerateArray().Select(row => row.GetProperty("id").GetString()).ToArray();
            var comparison = await workspace.RequestAsync("inference_compare", new { project_path = workspace.ProjectPath, run_ids = runIds });
            Require(comparison.GetProperty("ground_truth_count").GetInt32() == reviewImages.Length, workspace);
            WriteSmokeLog("WPF model settings, VLM preview, encrypted ORT inference and archived model comparison passed");
            var synthesis = await workspace.RequestAsync("synthesis_page", new { project_path = workspace.ProjectPath, action = "state" });
            var learned = await workspace.RequestAsync("learned_generation", new { project_path = workspace.ProjectPath, action = "state" });
            Require(synthesis.GetProperty("classes").GetArrayLength() == 1 && learned.GetProperty("classes").GetArrayLength() == 2, workspace);
            var recent = await workspace.RequestAsync("project_recent");
            Require(recent.GetProperty("paths")[0].GetString() == workspace.ProjectPath, workspace);
            await workspace.SaveProjectAsync();
            var tracking = await workspace.RequestAsync("training_history", new { project_path = workspace.ProjectPath });
            Require(tracking.GetProperty("runs").EnumerateArray().Any(row => row.GetProperty("best_epoch").GetInt32() == 1), workspace);
            var catalog = await workspace.RequestAsync("model_settings");
            Require(catalog.GetProperty("models").GetArrayLength() >= 44, workspace);
            var vlm = await workspace.RequestAsync("vlm_settings");
            Require(vlm.GetProperty("models").GetArrayLength() >= 2, workspace);
            if (epochs > 1)
            {
                // Keep the exported U-Net artifacts intact. Train a different backbone for the
                // comparison screen only after the original inference/export assertions.
                await workspace.TrainModelAsync("CrackSegNet", new
                {
                    model_id = "cracksegnet", training_mode = "builtin_scratch", device = "cpu", epochs,
                    batch_size = 2, input_size = 48, in_channels = 3, use_amp = false
                });
                await window.Analysis.VerifyComparisonAsync(Path.Combine(root, "model-comparison.csv"));
                await window.CaptureSmokePageAsync(SmokePage.Analysis, "11-analysis.png");
                window.Analysis.Tabs.SelectedIndex = 1;
                await window.CaptureSmokePageAsync(SmokePage.Analysis, "12-analysis-metrics.png");
                window.Analysis.Tabs.SelectedIndex = 2;
                await window.CaptureSmokePageAsync(SmokePage.Analysis, "13-analysis-settings.png");
                window.Analysis.Tabs.SelectedIndex = 3;
                await window.CaptureSmokePageAsync(SmokePage.Analysis, "14-analysis-epochs.png");
                window.Analysis.Tabs.SelectedIndex = 4;
                await window.CaptureSmokePageAsync(SmokePage.Analysis, "15-analysis-logs.png");
                window.Analysis.Tabs.SelectedIndex = 5;
                await window.CaptureSmokePageAsync(SmokePage.Analysis, "16-analysis-replay.png");
                WriteSmokeLog("WPF model analysis: U-Net Lite and CrackSegNet, three real runs, baseline, settings, paired loss curves, log selection and comparison CSV");
            }
            var copyDirectory = Path.Combine(root, "검증 복사본");
            await window.VerifyProjectCopyAsync(copyDirectory);
            Require(File.Exists(Path.Combine(project, Path.GetFileName(workspace.ProjectPath))) &&
                Directory.Exists(Path.Combine(copyDirectory, "inference-runs")) && File.Exists(workspace.CheckpointPath), workspace);
            WriteSmokeLog("WPF project copy: source, checkpoint and archived inspections preserved, live inference and export settings reset");
            foreach (var task in new[] { "detect", "obb" })
            {
                await workspace.CreateProjectAsync(Path.Combine(root, task), task, ["crack"], task);
                await workspace.EditDatasetAsync(new
                {
                    action = "import", target_split = "train",
                    paths = new[] { Path.Combine(data, "images", "val", "0.png") },
                });
                await window.VerifyDatasetBoxesAsync();
                await window.CaptureSmokePageAsync(SmokePage.Dataset, task == "detect" ? "09-detection.png" : "10-obb.png");
            }
            WriteSmokeLog("WPF detection/OBB boxes: import, draw, undo/redo, exact save and reopen");

            string recovery = Path.Combine(root, "recovery");
            await workspace.CreateSegmentationAsync(recovery, "정답 연결 검증", ["background", "crack"]);
            File.Copy(import, Path.Combine(recovery, "data", "images", "train", "renamed.png"));
            File.Copy(Path.Combine(data, "masks", "val", "0.png"), Path.Combine(recovery, "data", "masks", "train", "0.png"));
            await window.Dataset.VerifyRelinkAndReviewAsync();
            WriteSmokeLog("WPF dataset: relink renamed image, review final filtered item and clear viewer");

            // A separate, explicitly synthetic archive exercises multiple results
            // regardless of the predictions from the trained smoke model above.
            string probe = Path.Combine(root, "review-probe");
            if (Directory.Exists(probe))
            {
                string projectPath = Path.Combine(root, "review-project");
                await workspace.CreateSegmentationAsync(projectPath, "합성 검사 · 화면 검증", ["background", "crack", "FM", "chip"]);
                string archive = Directory.CreateDirectory(Path.Combine(projectPath, "inference-runs")).FullName;
                string id = new string('c', 32);
                Directory.Move(Path.Combine(probe, id), Path.Combine(archive, id));
                window.Navigation.SelectedIndex = (int)SmokePage.Inference;
                WriteSmokeLog(await window.Review.VerifyFindingsAsync(id));
                await window.CaptureSmokePageAsync(SmokePage.Inference, "23-image-findings.png");
            }
        }

        window.Close();
    }

    private static void Require(bool condition, Workspace workspace)
    {
        if (!condition)
            throw new InvalidOperationException($"{workspace.Status}{Environment.NewLine}{workspace.LogText}");
    }

    private static void WriteSmokeLog(string message)
    {
        var path = Environment.GetEnvironmentVariable("DEEPSTUDIO_SMOKE_LOG");
        if (!string.IsNullOrWhiteSpace(path))
            File.AppendAllText(path, message + Environment.NewLine);
    }
}
