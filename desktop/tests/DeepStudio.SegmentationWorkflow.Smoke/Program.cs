using System.Diagnostics;
using System.Text.Json;
using DeepStudio.App;
using DeepStudio.EngineClient;

if (args.Length != 2)
    throw new ArgumentException("Supply Python executable and DeepStudio repository root.");

string python = Path.GetFullPath(args[0]);
string repo = Path.GetFullPath(args[1]);
string temp = Directory.CreateTempSubdirectory("dvs-wpf-segment-").FullName;
using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(4));
CancellationToken token = deadline.Token;
try
{
    await using var engine = EngineConnection.Start(python, repo, Path.Combine(temp, "작업 기록"));
    try
    {
        string directory = Path.Combine(temp, "크랙 검사");
        var workflow = new SegmentationWorkflow(engine);
        var created = await workflow.CreateAsync(directory, "분할", ["background", "crack"]).WaitAsync(token);
        string projectPath = created.GetProperty("project").GetProperty("filepath").GetString()!;
        string digest = created.GetProperty("project_digest").GetString()!;
        Require(File.Exists(projectPath), "new project file");

        await RunPythonAsync("make_fixture", directory, token);
        var events = new List<string>();
        void Collect(JsonElement data) => events.Add(data.GetProperty("event").GetString()!);

        var trained = await workflow.TrainAsync(projectPath, digest, new(1, 2, 48, "cpu", false), Collect).WaitAsync(token);
        Require(trained.Status == "completed", "training status");
        Require(workflow.ActiveJobId is null, "finished training no longer active");
        var run = trained.Output.GetProperty("runs").EnumerateArray().Single();
        string checkpoint = run.GetProperty("checkpoint_path").GetString()!;
        Require(File.Exists(checkpoint), "Best checkpoint file");
        Require(run.GetProperty("best_epoch").GetInt32() == 1, "Best epoch");
        Require(events.Contains("epoch_finished") && events.Contains("best_epoch_updated") && events.Contains("validation_classes"),
            "training and validation events reached the WPF workflow");
        await engine.SendAsync("read", new { job_id = trained.Id, offset = 0 }, token);
        var reopened = (await engine.SendAsync("project_open", new { path = projectPath }, token)).Payload!.Value;
        var persisted = reopened.GetProperty("project").GetProperty("runs").EnumerateArray().Single();
        Require(persisted.GetProperty("config_snapshot").GetProperty("job_id").GetString() == trained.Id,
            "Best run merged exactly once, even after a repeated read");

        string image = Path.Combine(directory, "data", "images", "val", "0.png");
        events.Clear();
        var prediction = await workflow.InferAsync(projectPath, checkpoint, image, Collect).WaitAsync(token);
        Require(prediction.Output.GetProperty("completed").GetInt32() == 1
            && prediction.Output.GetProperty("errors").GetInt32() == 0, "one successful inference");
        Require(events.Contains("inference_result"), "inference event");
        using (var saved = JsonDocument.Parse(File.ReadAllText(Path.Combine(prediction.ResultDirectory!, "0.json"))))
        {
            var row = saved.RootElement;
            Require(row.GetProperty("status").GetString() == "ok", "persisted prediction status");
            var pixelCounts = row.GetProperty("details").GetProperty("pixel_counts");
            Require(pixelCounts.EnumerateObject().Sum(count => count.Value.GetInt32()) == 48 * 64,
                "prediction counts span the original image");
        }

        string exportPath = Path.Combine(directory, "exports", "model.onnx");
        string keyPath = Path.Combine(directory, "exports", "model.key");
        string encryptedPath = Path.Combine(directory, "exports", "model.dvsenc");
        var plain = await workflow.ExportAsync(projectPath, checkpoint, exportPath, null, Collect).WaitAsync(token);
        Require(plain.Status == "completed" && File.Exists(exportPath), "verified ONNX export");
        await workflow.CreateKeyAsync(keyPath).WaitAsync(token);
        var encrypted = await workflow.ExportAsync(projectPath, checkpoint, encryptedPath, keyPath, Collect).WaitAsync(token);
        Require(encrypted.Output.GetProperty("encrypted").GetBoolean() && File.Exists(encryptedPath),
            "encrypted ONNX export");
        await RunPythonAsync("check_encrypted_export", directory, token);
        Console.WriteLine("Segmentation workflow passed: project, Best, original-size inference, FP32 and encrypted export.");
    }
    catch
    {
        Console.Error.WriteLine(engine.Diagnostics);
        throw;
    }
}
finally
{
    Directory.Delete(temp, recursive: true);
}

async Task RunPythonAsync(string helper, string directory, CancellationToken cancellationToken)
{
    var options = new ProcessStartInfo(python)
    {
        WorkingDirectory = repo,
        UseShellExecute = false,
    };
    options.Environment["PYTHONUTF8"] = "1";
    options.ArgumentList.Add("-B");
    options.ArgumentList.Add("-c");
    options.ArgumentList.Add("""
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path.cwd() / "desktop" / "scripts"))
        from wpf import check_encrypted_export, make_fixture
        checks = {"make_fixture": make_fixture, "check_encrypted_export": check_encrypted_export}
        checks[sys.argv[1]](Path(sys.argv[2]))
        """);
    options.ArgumentList.Add(helper);
    options.ArgumentList.Add(directory);
    using var process = Process.Start(options) ?? throw new IOException("Cannot start the fixture helper.");
    try
    {
        await process.WaitForExitAsync(cancellationToken);
    }
    catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
    {
        if (!process.HasExited)
            process.Kill(entireProcessTree: true);
        await process.WaitForExitAsync();
        throw;
    }
    Require(process.ExitCode == 0, helper + " exited with " + process.ExitCode);
}

static void Require(bool valid, string description)
{
    if (!valid)
        throw new InvalidOperationException("Failed check: " + description);
}
