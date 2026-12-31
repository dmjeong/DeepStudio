using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class BenchmarkWindow : Window
{
    private sealed record Measurement(
        string Backend, string Format, string Threads, string P50, string P95, string ModelP50, string Accuracy, string Status);
    private readonly ObservableCollection<Measurement> rows = [];
    private readonly Workspace workspace;
    private string? reportPath;
    private bool running;

    private readonly ExportOptions settings;
    private readonly string? checkpoint;
    private string? validationFolder;

    internal BenchmarkWindow(Workspace workspace, ExportOptions? options = null)
    {
        this.workspace = workspace;
        InitializeComponent();
        Results.ItemsSource = rows;
        settings = options ?? new();
        bool encrypted = workspace.LatestExport?.OutputPath.EndsWith(".dvsenc", StringComparison.OrdinalIgnoreCase) == true;
        if (!encrypted && settings.Merge is null && Workspace.IsExportCheckpoint(workspace.ExportCheckpointPath))
            checkpoint = workspace.ExportCheckpointPath;
        ReferenceNote.Text = checkpoint is null
            ? "기준 FP32 배포 JSON을 선택하세요. 암호화 모델은 비교에 사용하지 않습니다."
            : $"FP32 칸이 비면 {Path.GetFileName(checkpoint)}에서 임시 생성합니다. 보고서는 프로젝트 exports 폴더에 남깁니다.";
        ReferenceNote.ToolTip = checkpoint;
        if (workspace.BenchmarkInputs(settings) is { } export)
        {
            Fp32.Text = export.Fp32;
            ExistingFp16.Text = export.Fp16;
            Fp16.IsChecked = export.Fp16.Length > 0;
            ExistingInt8.Text = export.Int8;
            Int8.IsChecked = export.Int8.Length > 0;
        }
        if (Directory.Exists(settings.Calibration)) Calibration.Text = settings.Calibration;
        if (workspace.ProjectPath.Length != 0) Loaded += ApplyFolders;
    }

    private async void ApplyFolders(object sender, RoutedEventArgs e)
    {
        Loaded -= ApplyFolders;
        var project = workspace.ProjectPath;
        Start.IsEnabled = false;
        try
        {
            var paths = await workspace.RequestAsync("precision_defaults", new { project_path = project });
            if (!IsVisible || running || project != workspace.ProjectPath) return;
            if (Images.Text.Length == 0 && !Images.IsKeyboardFocusWithin)
            {
                Images.Text = paths.GetProperty("image_dir").GetString() ?? "";
                var split = paths.GetProperty("split").GetString();
                if (split is "train" or "val")
                    ReferenceNote.Text += $"  ·  test 폴더에 이미지가 없어 {split} 이미지를 사용합니다. 독립 시험용 폴더를 권장합니다.";
            }
            if (Calibration.Text.Length == 0 && !Calibration.IsKeyboardFocusWithin)
                Calibration.Text = paths.GetProperty("calibration_dir").GetString() ?? "";
            validationFolder = paths.GetProperty("validation_dir").GetString();
        }
        catch (Exception error) { Status.Text = "기본 폴더 확인 실패 · " + error.Message; }
        finally { if (!running) Start.IsEnabled = true; }
    }

    private async void Compare(object sender, RoutedEventArgs e)
    {
        try
        {
            bool temporary = string.IsNullOrWhiteSpace(Fp32.Text);
            if (temporary && !Workspace.IsExportCheckpoint(checkpoint))
                throw new ArgumentException("비교 기준으로 사용할 FP32 배포 JSON 또는 학습 체크포인트를 선택하세요.");
            string? validation = settings.ValidateImages ? settings.Validation ?? validationFolder : null;
            if (temporary && settings.ValidateImages && !Directory.Exists(validation))
                throw new ArgumentException("내보내기 설정에서 실제 검증 이미지 폴더를 확인하세요.");
            if (!int.TryParse(ImageCount.Text, CultureInfo.InvariantCulture, out int images) ||
                !int.TryParse(Repeats.Text, CultureInfo.InvariantCulture, out int repeats) ||
                !int.TryParse(Timeout.Text, CultureInfo.InvariantCulture, out int timeout))
                throw new ArgumentException("이미지 수·반복 횟수·단계 시간은 정수로 입력하세요.");
            await CompareAsync(new
            {
                kind = "precision_benchmark", project_path = temporary ? workspace.ProjectPath : null,
                checkpoint_path = temporary ? checkpoint : null, opset = settings.Opset,
                region_size = settings.Region, allow_precision_fallback = settings.Fallback,
                validation_dir = validation,
                fp32_path = Fp32.Text.Trim(), image_dir = Images.Text.Trim(),
                mask_dir = OptionalPath(Masks), calibration_dir = OptionalPath(Calibration), ramp_path = OptionalPath(Ramp),
                fp16_path = OptionalPath(ExistingFp16), int8_path = OptionalPath(ExistingInt8),
                sensitivity_dir = OptionalPath(Sensitivity), sensitivity_mask_dir = OptionalPath(SensitivityMasks),
                backends = new[] { (Ort.IsChecked == true ? "onnxruntime" : ""), (OpenVino.IsChecked == true ? "openvino" : "") }
                    .Where(name => name.Length != 0).ToArray(),
                thread_counts = Threads.Text.Trim(), image_count = images, repeats, stage_timeout = timeout, warmup = 2,
                run_fp16 = Fp16.IsChecked == true, run_int8 = Int8.IsChecked == true, run_ramp = UseRamp.IsChecked == true,
            });
        }
        catch (Exception error)
        {
            Status.Text = error.Message;
        }
    }

    internal async Task VerifyAsync(string images, string masks)
    {
        await CompareAsync(new
        {
            kind = "precision_benchmark", fp32_path = Fp32.Text, image_dir = images, mask_dir = masks,
            backends = new[] { "onnxruntime" }, thread_counts = "1", image_count = 2, repeats = 1, warmup = 1,
        });
        if (!File.Exists(reportPath) || rows.Count != 1 || rows[0].Status != "완료")
            throw new InvalidDataException("WPF 정밀도 비교 결과 또는 보고서가 없습니다.");
    }

    private async Task CompareAsync(object options)
    {
        if (running)
            return;
        rows.Clear();
        Log.Clear();
        Report.IsEnabled = false;
        reportPath = null;
        running = true;
        Start.IsEnabled = false;
        Stop.IsEnabled = true;
        Status.Text = "비교 중";
        try
        {
            var result = await workspace.RunWorkspaceJobAsync(options, "CPU 실행기와 정밀도 비교 중", ReadEvent);
            SetReport(result.Output.GetProperty("report_path").GetString());
            Status.Text = $"{result.Output.GetProperty("passed_count").GetInt32()}개 완료 · " +
                $"{result.Output.GetProperty("failed_count").GetInt32()}개 실패";
        }
        finally
        {
            running = false;
            Start.IsEnabled = true;
            Stop.IsEnabled = false;
        }
    }

    private void ReadEvent(JsonElement item)
    {
        var args = item.GetProperty("args");
        if (args.GetArrayLength() == 0)
            return;
        switch (item.GetProperty("event").GetString())
        {
            case "log_message":
                Log.AppendText(args[0].GetString() + Environment.NewLine);
                Log.ScrollToEnd();
                break;
            case "precision_row":
                var row = args[0];
                var backend = Field(row, "backend");
                var quality = row.TryGetProperty("accuracy", out var accuracy) && accuracy.ValueKind == JsonValueKind.Number
                    ? accuracy.GetDouble().ToString("P2") : Field(row, "foreground_miou", "P2");
                rows.Add(new(backend == "onnxruntime" ? "ONNX Runtime" : "OpenVINO",
                    Field(row, "precision"), Field(row, "threads"), Field(row, "p50_ms", "F2"),
                    Field(row, "p95_ms", "F2"), Field(row, "model_p50_ms", "F2"), quality, Field(row, "status")));
                if (row.TryGetProperty("detail", out var detail) && detail.ValueKind == JsonValueKind.String)
                    Log.AppendText(detail.GetString() + Environment.NewLine);
                break;
            case "precision_report":
                SetReport(args[0].GetString());
                break;
        }
    }

    private void SetReport(string? path)
    {
        reportPath = path;
        Report.IsEnabled = File.Exists(path);
        Report.ToolTip = path;
    }

    private async void Cancel(object sender, RoutedEventArgs e) => await workspace.CancelAsync();

    private void PickJson(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog { Filter = "ONNX 배포 설정 (*.json)|*.json" };
        if (dialog.ShowDialog(this) == true && sender is Button { Tag: string name } && FindName(name) is TextBox field)
            field.Text = dialog.FileName;
    }

    private void PickFolder(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFolderDialog { Title = "비교용 폴더 선택" };
        if (dialog.ShowDialog(this) == true && sender is Button { Tag: string name } && FindName(name) is TextBox field)
            field.Text = dialog.FolderName;
    }

    private void OpenReport(object sender, RoutedEventArgs e)
    {
        if (reportPath is null || !File.Exists(reportPath))
            return;
        try { Process.Start(new ProcessStartInfo(reportPath) { UseShellExecute = true }); }
        catch (Exception error) { Status.Text = error.Message; }
    }

    protected override void OnClosing(CancelEventArgs e)
    {
        if (running)
        {
            Status.Text = "비교가 끝난 뒤 닫거나 중지를 누르세요.";
            e.Cancel = true;
        }
        base.OnClosing(e);
    }

    private static string? OptionalPath(TextBox input) =>
        string.IsNullOrWhiteSpace(input.Text) ? null : input.Text.Trim();

    private static string Field(JsonElement row, string key, string? format = null)
    {
        if (!row.TryGetProperty(key, out var value) || value.ValueKind == JsonValueKind.Null)
            return "—";
        return format is not null && value.ValueKind == JsonValueKind.Number
            ? value.GetDouble().ToString(format) : value.ToString();
    }
}
