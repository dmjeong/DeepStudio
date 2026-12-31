using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Text.Json;

namespace DeepStudio.App;

internal sealed record TrainingEpoch(int Epoch, double? TrainLoss, double? ValLoss, double? Seconds,
    double? Elapsed, double? LearningRate, string Metrics)
{
    public string Duration => TrainingDashboardState.Duration(Seconds);
    public string TotalDuration => TrainingDashboardState.Duration(Elapsed);
}
internal sealed record TrainingMetric(string Name, string Display);
internal sealed record ValidationClass(string Name, string Metrics);
internal sealed record TrainingLayer(string Name, string Input, string Output, string Minimum, string Maximum, string Mean,
    string Finite, string Gradient, string GradientFinite, string Variance, string ZeroPercent, string Norm, string State);
internal sealed record ConfusionRow(string Class, string Values);

internal sealed class TrainingDashboardState : INotifyPropertyChanged
{
    private const string EmptyLayers = "관찰 기록이 없습니다. 지원 모델은 학습 상세 설정에서 ‘레이어 관찰 사용’을 켤 수 있습니다.";
    private static readonly IReadOnlyDictionary<string, string> Labels = new Dictionary<string, string>
    {
        ["train_loss"] = "Train Loss", ["val_loss"] = "Val Loss", ["accuracy"] = "Accuracy",
        ["accuracy_top5"] = "Top-5 Accuracy", ["precision"] = "Precision", ["recall"] = "Recall",
        ["precision_macro"] = "Precision (macro)", ["recall_macro"] = "Recall (macro)", ["f1_macro"] = "F1 (macro)",
        ["f1"] = "F1", ["mIoU"] = "mIoU", ["dice_score"] = "Dice Score", ["pixel_accuracy"] = "Pixel Accuracy",
        ["iou"] = "IoU", ["dice"] = "Dice", ["prompt_dice"] = "Prompt Dice", ["prompt_iou"] = "Prompt IoU",
        ["mAP_50"] = "mAP@0.50", ["mAP_50_95"] = "mAP@0.50–0.95", ["AR100"] = "AR@100",
        ["metrics/mAP50-95"] = "mAP@0.50–0.95", ["metrics/mAP50-95(B)"] = "mAP@0.50–0.95",
        ["mAP50_95"] = "mAP@0.50–0.95", ["ap_50"] = "AP@0.50", ["ap_50_95"] = "AP@0.50–0.95",
        ["detection_tp"] = "TP", ["detection_fp"] = "FP", ["detection_fn"] = "FN",
        ["detection_support"] = "정답 박스 수", ["auroc"] = "AUROC", ["recon_loss"] = "Reconstruction Loss",
        ["support"] = "정답 수", ["predicted_pixels"] = "예측 픽셀 수"
    };
    private static readonly HashSet<string> NonMetrics = ["epoch", "best_epoch", "is_best", "learning_rate", "lr",
        "selected_value", "selection_value", "sample_count", "num_classes", "num_samples", "threshold",
        "optimal_threshold", "anomaly_threshold", "total_seconds"];
    private static readonly HashSet<string> UndefinedDetectionMetrics = ["mAP_50", "mAP_50_95", "AR100", "ap_50", "ap_50_95"];

    private readonly SortedDictionary<int, TrainingEpoch> history = new();
    private readonly Dictionary<int, ValidationClass[]> validation = new();
    private readonly Dictionary<int, double?> pendingRates = new();
    private readonly ObservableCollection<TrainingEpoch> rows = [];
    private string[] classNames = [];
    private string task = "";

    internal TrainingDashboardState() => Epochs = new(rows);
    public event PropertyChangedEventHandler? PropertyChanged;

    public ReadOnlyObservableCollection<TrainingEpoch> Epochs { get; }
    public TrainingEpoch? Latest { get; private set; }
    public string LatestEpoch => Latest?.Epoch.ToString() ?? "—";
    public string RecentDuration => Duration(Latest?.Seconds);
    public string TotalDuration => Duration(Latest?.Elapsed);
    public string RecentLearningRate => Latest?.LearningRate?.ToString("G5") ?? "—";
    public string BestTitle => BestEpoch switch
    {
        null => "Best 체크포인트가 저장되면 해당 에폭의 성능을 표시합니다.",
        int epoch when BestMetrics.Count == 0 => $"Best 에폭 {epoch} · 저장된 요약 지표가 없습니다.",
        int epoch => $"에폭 {epoch}에서 저장한 체크포인트의 지표"
    };
    public string LossPlaceholder => Latest is null && BestEpoch is null
        ? "첫 에폭이 끝나면 학습과 검증 손실을 표시합니다."
        : Epochs.Any(row => row.TrainLoss.HasValue || row.ValLoss.HasValue)
            ? "" : "이 실행에는 에폭별 손실 기록이 없습니다.";
    public int? BestEpoch { get; private set; }
    public IReadOnlyList<TrainingMetric> BestMetrics { get; private set; } = [];
    public IReadOnlyList<ValidationClass> LatestValidation { get; private set; } = [];
    public IReadOnlyList<ValidationClass> BestValidation { get; private set; } = [];
    public IReadOnlyList<TrainingLayer> Layers { get; private set; } = [];
    public IReadOnlyList<ConfusionRow> Confusion { get; private set; } = [];
    public string ConfusionColumns { get; private set; } = "";
    public string EvaluationNote { get; private set; } = "";
    public string LayerTitle { get; private set; } = EmptyLayers;

    internal void SetProject(string task, string[] classNames)
    {
        this.task = task;
        this.classNames = classNames;
        Reset();
    }

    internal void Reset()
    {
        rows.Clear();
        history.Clear();
        validation.Clear();
        pendingRates.Clear();
        BestEpoch = null;
        BestMetrics = [];
        LatestValidation = [];
        BestValidation = [];
        Layers = [];
        Confusion = [];
        ConfusionColumns = "";
        EvaluationNote = "";
        LayerTitle = EmptyLayers;
        UpdateLatest();
        Changed(nameof(BestEpoch), nameof(BestTitle), nameof(BestMetrics), nameof(BestValidation), nameof(Confusion), nameof(ConfusionColumns),
            nameof(EvaluationNote), nameof(Layers), nameof(LayerTitle));
    }

    internal void Apply(string name, JsonElement args)
    {
        switch (name)
        {
            case "epoch_finished" when args.GetArrayLength() >= 4 && Integer(args[0]) is int epoch:
                var metric = args[3];
                pendingRates.Remove(epoch, out var pendingRate);
                UpdateEpoch(new(epoch, Number(args[1]), Number(args[2]), Nonnegative(metric, "epoch_time_sec"),
                    Nonnegative(metric, "elapsed_time_sec"), Number(At(metric, "learning_rate")) ?? pendingRate ?? history.GetValueOrDefault(epoch)?.LearningRate,
                    string.Join(" · ", MetricValues(metric).Where(pair => pair.Value.HasValue)
                        .Select(pair => $"{Label(pair.Key)} {Format(pair.Key, pair.Value)}"))));
                break;
            case "lr_updated" when args.GetArrayLength() >= 2 && Integer(args[0]) is int step:
                var rate = Number(args[1]);
                if (history.TryGetValue(step, out var current))
                    UpdateEpoch(current with { LearningRate = rate });
                else
                    pendingRates[step] = rate;
                break;
            case "validation_classes" when args.GetArrayLength() >= 2 && Integer(args[0]) is int validationEpoch:
                validation[validationEpoch] = ClassTable(args[1]);
                RefreshValidation();
                break;
            case "best_epoch_updated" when args.GetArrayLength() >= 4 && Integer(args[0]) is int best:
                var values = MetricValues(args[3]).ToDictionary(pair => pair.Key, pair => pair.Value);
                values["train_loss"] = Number(args[1]);
                values["val_loss"] = Number(args[2]);
                SetBest(best, values);
                RenderEvaluation(args[3]);
                break;
            case "eval_finished" when args.GetArrayLength() > 0:
                RenderEvaluation(args[0]);
                break;
            case "layer_debug" when args.GetArrayLength() > 0:
                RenderLayers(args[0]);
                break;
        }
    }

    internal void Restore(JsonElement run, JsonElement saved)
    {
        var fullHistory = At(run, "metrics_history");
        var config = At(run, "config_snapshot");
        if (history.Count == 0 && fullHistory.ValueKind == JsonValueKind.Object)
        {
            var absolute = At(fullHistory, "epoch");
            var columns = fullHistory.EnumerateObject().Where(pair => pair.Value.ValueKind == JsonValueKind.Array).ToArray();
            // Legacy resumed upstream runs without epoch identifiers cannot be aligned to absolute epochs.
            var epochCount = absolute.ValueKind == JsonValueKind.Array ? absolute.GetArrayLength()
                : Text(At(At(config, "training"), "training_mode")) == "upstream_resume" ? 0
                : columns.Select(pair => pair.Value.GetArrayLength()).DefaultIfEmpty().Max();
            var rates = At(run, "lr_history");
            for (int index = 0; index < epochCount; index++)
            {
                int? epoch = absolute.ValueKind == JsonValueKind.Array ? Integer(Element(absolute, index)) : index + 1;
                if (epoch is not int step)
                    continue;
                double? Value(string key) => Number(Element(At(fullHistory, key), index));
                var metrics = columns.Where(pair => IsMetric(pair.Name) && pair.Name is not ("train_loss" or "val_loss"))
                    .Select(pair => (pair.Name, Value: Number(Element(pair.Value, index))))
                    .Where(pair => pair.Value.HasValue)
                    .Select(pair => $"{Label(pair.Name)} {Format(pair.Name, pair.Value)}");
                var row = new TrainingEpoch(step, Value("train_loss"), Value("val_loss"), Value("epoch_time_sec"),
                    Value("elapsed_time_sec"), Number(Element(rates, index)) ?? Value("learning_rate"), string.Join(" · ", metrics));
                history[step] = row;
            }
            foreach (var row in history.Values.Reverse())
                rows.Add(row);
            UpdateLatest();
        }
        if (Integer(At(run, "best_epoch")) is int best && best > 0)
        {
            var savedSelection = At(config, "best_selection");
            var metrics = At(saved, "metrics");
            if (metrics.ValueKind != JsonValueKind.Object && Integer(At(savedSelection, "epoch")) == best)
                metrics = At(savedSelection, "metrics");
            SetBest(best, MetricValues(metrics));
        }
        RenderEvaluation(At(run, "eval_results"));
        var latestLayer = At(At(config, "layer_debug"), "latest");
        if (latestLayer.ValueKind == JsonValueKind.Object)
            RenderLayers(latestLayer);
    }

    private void UpdateEpoch(TrainingEpoch epoch)
    {
        history[epoch.Epoch] = epoch;
        int index = 0;
        while (index < rows.Count && rows[index].Epoch > epoch.Epoch)
            ++index;
        if (index < rows.Count && rows[index].Epoch == epoch.Epoch)
            rows[index] = epoch;
        else
            rows.Insert(index, epoch);
        UpdateLatest();
    }

    private void UpdateLatest()
    {
        Latest = history.Count == 0 ? null : history.Last().Value;
        Changed(nameof(Latest), nameof(LatestEpoch), nameof(RecentDuration), nameof(TotalDuration),
            nameof(RecentLearningRate), nameof(LossPlaceholder));
        RefreshValidation();
    }

    private void RefreshValidation()
    {
        var recent = Latest is TrainingEpoch epoch ? validation.GetValueOrDefault(epoch.Epoch) : null;
        LatestValidation = recent ?? [];
        if (BestEpoch is int best && validation.TryGetValue(best, out var bestClasses))
            BestValidation = bestClasses;
        Changed(nameof(LatestValidation), nameof(BestValidation));
    }

    private void SetBest(int epoch, IEnumerable<KeyValuePair<string, double?>> metrics)
    {
        if (BestEpoch != epoch)
            BestValidation = [];
        BestEpoch = epoch;
        BestMetrics = metrics.OrderBy(pair => pair.Key switch { "train_loss" => 0, "val_loss" => 1, _ => 2 })
            .Select(pair => new TrainingMetric(Label(pair.Key), Format(pair.Key, pair.Value))).ToArray();
        Changed(nameof(BestEpoch), nameof(BestTitle), nameof(BestMetrics), nameof(LossPlaceholder));
        RefreshValidation();
    }

    private void RenderEvaluation(JsonElement evaluation)
    {
        if (evaluation.ValueKind != JsonValueKind.Object)
            return;
        var classes = At(evaluation, "per_class");
        if (classes.ValueKind != JsonValueKind.Array)
            classes = At(evaluation, "detection_per_class");
        if (classes.ValueKind == JsonValueKind.Array && classes.GetArrayLength() > 0)
            BestValidation = ClassTable(classes);
        var protocol = At(evaluation, "detection_evaluation");
        if (protocol.ValueKind == JsonValueKind.Object)
        {
            var unit = Text(At(protocol, "unit")) switch { "patch" => "패치별", "image" => "이미지별", _ => "" };
            var source = Text(At(protocol, "split"));
            var type = Text(At(protocol, "protocol")) switch { "coco" => "COCO AP", "voc11" => "VOC 11점 AP", var value => value };
            var thresholds = Number(At(protocol, "confidence")) is double confidence && Number(At(protocol, "iou")) is double iou
                ? $"Precision/Recall 조건 · 점수 ≥ {confidence:0.00} · IoU ≥ {iou:0.00}" : "";
            EvaluationNote = string.Join(" · ", new[] { source, unit, type, thresholds }.Where(value => value.Length > 0));
        }
        var matrix = At(evaluation, "confusion_matrix");
        if (matrix.ValueKind == JsonValueKind.Array && matrix.GetArrayLength() > 0)
        {
            string[] names = task == "anomaly" ? ["Normal", "Anomaly"] : classNames;
            string Name(int index) => index < names.Length ? names[index] : (index + 1).ToString();
            ConfusionColumns = "예측   " + string.Join("   |   ", Enumerable.Range(0, matrix.GetArrayLength()).Select(Name));
            Confusion = matrix.EnumerateArray().Select((row, index) => new ConfusionRow(Name(index),
                row.ValueKind == JsonValueKind.Array ? string.Join("   |   ", row.EnumerateArray()
                    .Select(value => Number(value)?.ToString("N0") ?? "—")) : "")).ToArray();
        }
        Changed(nameof(BestValidation), nameof(EvaluationNote), nameof(ConfusionColumns), nameof(Confusion));
    }

    private void RenderLayers(JsonElement snapshot)
    {
        var layers = At(snapshot, "layers");
        if (layers.ValueKind != JsonValueKind.Object)
            return;
        string phase = Text(At(snapshot, "phase")) == "validation" ? "Val" : "Train";
        LayerTitle = $"{phase} · Epoch {Text(At(snapshot, "epoch"))} · Batch {Text(At(snapshot, "batch"))}";
        Layers = layers.EnumerateObject().Select(pair =>
        {
            var record = pair.Value;
            var output = At(record, "output");
            if (output.ValueKind != JsonValueKind.Object)
                output = At(record, "eval_output");
            var gradient = At(record, "gradient");
            return new TrainingLayer(pair.Name, Text(At(record, "input_shapes")), Text(At(output, "shape")),
                Format("", Number(At(output, "min"))), Format("", Number(At(output, "max"))),
                Format("", Number(At(output, "mean"))), Text(At(output, "finite")),
                Format("", Number(At(gradient, "mean"))), Text(At(gradient, "finite")),
                Format("", Number(At(output, "variance"))),
                Number(At(output, "zero_fraction")) is double zeros ? zeros.ToString("P1") : "—",
                Format("", Number(At(gradient, "norm"))),
                Text(At(record, "parameter_state")) switch
                {
                    "frozen" => "동결",
                    "parameterless" => "파라미터 없음",
                    "trainable" when gradient.ValueKind != JsonValueKind.Object => "기울기 미관측",
                    "trainable" => "학습",
                    _ => "—"
                });
        }).ToArray();
        Changed(nameof(LayerTitle), nameof(Layers));
    }

    private static ValidationClass[] ClassTable(JsonElement classes) => classes.ValueKind != JsonValueKind.Array ? []
        : classes.EnumerateArray().Where(row => Text(At(row, "name")).Length > 0)
            .Select(row => new ValidationClass(Text(At(row, "name")), string.Join(" · ", MetricValues(row)
                .Where(pair => pair.Key is not ("class_id" or "id" or "active"))
                .Select(pair => $"{Label(pair.Key)} {Format(pair.Key, pair.Value)}")))).ToArray();

    private static IEnumerable<KeyValuePair<string, double?>> MetricValues(JsonElement obj) =>
        obj.ValueKind != JsonValueKind.Object ? [] : obj.EnumerateObject()
            .Where(pair => IsMetric(pair.Name) && pair.Value.ValueKind is JsonValueKind.Null or JsonValueKind.Number)
            .Select(pair => new KeyValuePair<string, double?>(pair.Name, Number(pair.Value)));

    private static bool IsMetric(string name) => !NonMetrics.Contains(name) &&
        !name.EndsWith("_sec", StringComparison.Ordinal) && !name.EndsWith("_seconds", StringComparison.Ordinal) &&
        !name.EndsWith("_hms", StringComparison.Ordinal);

    internal static string Label(string key) => Labels.GetValueOrDefault(key, key);
    internal static double? Number(JsonElement value) => value.ValueKind == JsonValueKind.Number
        && value.TryGetDouble(out double parsed) && double.IsFinite(parsed) ? parsed : null;
    internal static JsonElement At(JsonElement value, string key) =>
        value.ValueKind == JsonValueKind.Object && value.TryGetProperty(key, out var item) ? item : default;
    private static double? Nonnegative(JsonElement row, string key) => Number(At(row, key)) is double value && value >= 0 ? value : null;
    private static int? Integer(JsonElement value) => value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int number) ? number : null;
    private static JsonElement Element(JsonElement value, int index) =>
        value.ValueKind == JsonValueKind.Array && index < value.GetArrayLength() ? value[index] : default;
    private static string Text(JsonElement value) => value.ValueKind == JsonValueKind.String ? value.GetString() ?? ""
        : value.ValueKind is JsonValueKind.Undefined or JsonValueKind.Null ? "" : value.ToString();
    private static string Format(string key, double? value) => value is not double number || number < 0 && UndefinedDetectionMetrics.Contains(key)
        ? "—" : key is "support" or "predicted_pixels" or "detection_support" or "detection_tp" or "detection_fp" or "detection_fn"
        ? number.ToString("N0") : number.ToString(key.Length == 0 ? "G5" : "0.0000");
    internal static string Duration(double? seconds)
    {
        if (seconds is not double value || !double.IsFinite(value) || value < 0)
            return "—";
        if (value < 60 || value >= TimeSpan.MaxValue.TotalSeconds)
            return $"{value:0.0} s";
        var elapsed = TimeSpan.FromSeconds(value);
        return elapsed.ToString(value < 3600 ? @"mm\:ss" : value < 86400 ? @"hh\:mm\:ss" : @"d\.hh\:mm\:ss");
    }

    private void Changed(params string[] names)
    {
        foreach (string name in names)
            PropertyChanged?.Invoke(this, new(name));
    }
}
