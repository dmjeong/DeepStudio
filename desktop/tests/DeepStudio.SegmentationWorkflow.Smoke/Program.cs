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
        var fp32 = ExportArtifacts.Read(plain.Output, encrypted: false);
        string modelPath = plain.Output.GetProperty("output_path").GetString()!;
        Require(fp32 == new ExportArtifacts(modelPath, Fp32: Path.ChangeExtension(modelPath, ".json")),
            "verified FP32 export supplies the benchmark reference");
        foreach (var precision in new[] { "float16", "int8" })
        {
            string path = Path.Combine(Path.GetDirectoryName(modelPath)!, precision, "candidate.onnx");
            // Inactive folders must not reach the bridge, which rejects relative paths.
            var options = new ExportOptions(Precision: precision, Fallback: true, Validation: "inactive-validation",
                Calibration: precision == "int8" ? Path.Combine(directory, "data", "images", "train") : "inactive-calibration",
                CalibrationCount: precision == "int8" ? 1 : 0);
            var candidate = await workflow.ExportAsync(projectPath, checkpoint, path, null, Collect, options,
                selectedCheckpoint: true).WaitAsync(token);
            string config = Path.ChangeExtension(path, ".json");
            using var deployment = JsonDocument.Parse(File.ReadAllText(config));
            Require(deployment.RootElement.GetProperty("export").GetProperty("precision").GetString() == precision,
                $"{precision} precision recorded in the deployed configuration");
            var expected = precision == "float16" ? new ExportArtifacts(path, Fp16: config)
                : new ExportArtifacts(path, Int8: config);
            Require(ExportArtifacts.Read(candidate.Output, encrypted: false) == expected,
                $"{precision} export supplies the selected benchmark candidate");
            var reloaded = await workflow.InferAsync(projectPath, config, image, Collect).WaitAsync(token);
            Require(reloaded.Output.GetProperty("completed").GetInt32() == 1 &&
                reloaded.Output.GetProperty("errors").GetInt32() == 0, $"{precision} deployment reload and inference");
        }
        await RunPythonAsync("make_sam2", directory, token);
        var sam2 = await workflow.ExportAsync(projectPath, Path.Combine(directory, "sam2.pt"),
            Path.Combine(temp, "sam2.onnx"), null, Collect).WaitAsync(token);
        var pair = ExportArtifacts.Read(sam2.Output, encrypted: false);
        string manifest = sam2.Output.GetProperty("config_path").GetString()!;
        Require(pair == new ExportArtifacts(manifest, Fp32: manifest),
            "multi-file SAM2 export supplies its deployment manifest");
        var comparison = await workflow.RunJobAsync(new
        {
            kind = "precision_benchmark", fp32_path = pair.Fp32, image_dir = Path.GetDirectoryName(image),
            image_count = 1, repeats = 1, warmup = 0, thread_counts = "1",
        }, Collect).WaitAsync(token);
        Require(comparison.Output.GetProperty("passed_count").GetInt32() == 1 &&
            File.Exists(comparison.Output.GetProperty("report_path").GetString()), "SAM2 FP32 comparison report");
        string decoder = sam2.Output.GetProperty("decoder_path").GetString()!;
        File.Delete(decoder);
        var incomplete = (await engine.SendAsync("read", new { job_id = sam2.Id }, token)).Payload!.Value;
        Require(incomplete.GetProperty("job").GetProperty("status").GetString() == "failed",
            "bridge rejects the incomplete SAM2 export");
        try
        {
            ExportArtifacts.Read(sam2.Output, encrypted: false);
            throw new InvalidOperationException("A missing SAM2 decoder must fail the export check.");
        }
        catch (FileNotFoundException error) when (error.FileName == decoder) { }
        await workflow.CreateKeyAsync(keyPath).WaitAsync(token);
        var encrypted = await workflow.ExportAsync(projectPath, checkpoint, encryptedPath, keyPath, Collect).WaitAsync(token);
        Require(encrypted.Output.GetProperty("encrypted").GetBoolean() && File.Exists(encryptedPath),
            "encrypted ONNX export");
        Require(ExportArtifacts.Read(encrypted.Output, encrypted: true) == new ExportArtifacts(encrypted.Output.GetProperty("output_path").GetString()!),
            "encrypted exports do not supply a plaintext benchmark reference");
        await RunPythonAsync("check_encrypted_export", directory, token);
        Console.WriteLine("Segmentation workflow passed: project, Best, inference, precision presets, SAM2 CPU comparison and encrypted export.");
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
        def make_sam2(directory):
            import torch
            from tests.test_sam2_export import TinySamEncoder, TinySamDecoder
            torch.save({"type": "sam2", "backend": "sam2", "task": "segment", "variant": "Hiera Tiny",
                        "input_size": [2, 3], "mask_size": [2, 2],
                        "encoder": TinySamEncoder().eval(), "decoder": TinySamDecoder().eval()}, directory / "sam2.pt")
        checks = {"make_fixture": make_fixture, "check_encrypted_export": check_encrypted_export, "make_sam2": make_sam2}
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
