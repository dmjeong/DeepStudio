using System.Globalization;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class MainWindow
{
    private sealed record ModelOption(string Id, string Name);
    private sealed record ModeOption(string Id, string Name, string Help, bool RequiresCheckpoint, JsonElement Asset, JsonElement Capabilities)
    {
        public string PreparedPath { get; set; } = Asset.ValueKind == JsonValueKind.Object ? Get(Asset, "path") : "";
        public string MissingAsset => Asset.ValueKind == JsonValueKind.Object && !System.IO.File.Exists(PreparedPath)
            ? Get(Asset, "file") : "";
    }
    private string trainingProject = "";
    private bool updatingTraining;
    private int trainingRevision;
    private int? fixedInputSize;
    private JsonElement recipeDefaults;
    private Dictionary<string, object?> recipeOverrides = [];

    internal async Task VerifyTrainingFormAsync()
    {
        HashSet<string> RecipeKeys()
        {
            var dialog = CreateRecipeWindow() ?? throw new InvalidOperationException("학습 상세 설정을 열 수 없습니다.");
            var keys = dialog.EditableKeys.ToHashSet();
            var choices = dialog.BestKeys;
            dialog.Close();
            if (TrainingModel.SelectedValue as string == "unet_lite" &&
                !choices.SequenceEqual(new[] { "engine_default", "mIoU", "dice_score", "val_loss" }))
                throw new InvalidOperationException("분할 Best 기준이 엔진과 일치하지 않습니다.");
            return keys;
        }

        await RefreshTrainingFormAsync();
        TrainingCrop.IsChecked = true;
        TrainingCropWidth.Text = "51";
        TrainingCropHeight.Text = "37";
        await SelectTrainingModelAsync("sam2_hiera_tiny");
        if (TrainingModel.SelectedValue as string != "sam2_hiera_tiny" ||
            SizeInput.IsEnabled || SizeInput.Text != "1024" || !OriginalSize.IsEnabled)
            throw new InvalidOperationException("SAM2의 고정 입력 크기와 원본 크기 학습 설정을 확인하세요.");
        if (!RecipeKeys().SetEquals(["learning_rate", "weight_decay", "horizontal_flip", "rotation", "color_jitter"]))
            throw new InvalidOperationException("SAM2 상세 설정과 실제 학습 항목이 다릅니다.");
        var options = new Dictionary<string, object?>();
        if (TrainingCropPanel.Visibility != Visibility.Visible || TrainingCrop.IsChecked != true ||
            !TrainingCrop.IsEnabled || TrainingCropWidth.IsEnabled || !TrainingHelp.Text.Contains("해제"))
            throw new InvalidOperationException("SAM2에서 기존 중앙 판정 영역 설정을 확인하고 해제할 수 없습니다.");
        TrainingCrop.IsChecked = false;
        ApplyMode();
        if (TrainingCrop.IsEnabled || !TryAddTrainingCrop(options) || options["patchcore_crop_enabled"] is not false)
            throw new InvalidOperationException("SAM2 학습 요청에 중앙 판정 영역 해제가 반영되지 않았습니다.");
        if (UnetC2Psa.Visibility != Visibility.Collapsed)
            throw new InvalidOperationException("SAM2에 U-Net 전용 설정이 노출됩니다.");
        await SelectTrainingModelAsync("unet_resnet18");
        if (UnetC2Psa.Visibility != Visibility.Visible || UnetC2Psa.IsChecked != false)
            throw new InvalidOperationException("U-Net ResNet18의 C2PSA 기본값을 확인하세요.");
        UnetC2Psa.IsChecked = true;
        await SelectTrainingModelAsync("unet_lite");
        if (UnetC2Psa.Visibility != Visibility.Visible || UnetC2Psa.IsChecked != false)
            throw new InvalidOperationException("모델 변경 후 C2PSA 설정이 이전 모델에서 남았습니다.");
        if (TrainingModel.SelectedValue as string != "unet_lite" || !SizeInput.IsEnabled ||
            TrainingMode.ItemsSource is not ModeOption[] modes ||
            !modes.Any(mode => mode.Id == "builtin_scratch") ||
            modes.Any(mode => mode.Id == "builtin_finetune"))
            throw new InvalidOperationException("U-Net Lite 모델 및 학습 모드가 현재 엔진과 다릅니다.");
        if (!RecipeKeys().IsSupersetOf(["optimizer", "scheduler", "warmup_epochs", "early_stop_patience",
            "class_weights", "segmentation_loss", "freeze_backbone", "backbone_lr_mult", "selection_metric"]))
            throw new InvalidOperationException("U-Net Lite 학습 상세 설정 일부가 누락되었습니다.");
        // The worker uses the anomaly method even for legacy projects without a model ID.
        var patchcore = new TrainingRecipeWindow(recipeDefaults, JsonSerializer.SerializeToElement(new
        {
            patchcore = true, augmentation = new[] { "horizontal_flip", "rotation", "color_jitter" }
        }), new Dictionary<string, object?>(), "anomaly", "", false);
        var fitKeys = patchcore.EditableKeys.ToHashSet();
        patchcore.Close();
        if (!fitKeys.IsSupersetOf(["patchcore_weights", "patchcore_append", "patchcore_sampling_ratio", "rotation"]) ||
            fitKeys.Overlaps(["optimizer", "learning_rate", "scheduler", "freeze_backbone"]))
            throw new InvalidOperationException("PatchCore 특징 수집과 학습 상세 설정 항목이 다릅니다.");
        TrainingCrop.IsChecked = true;
        ApplyMode();
        if (!TrainingCrop.IsEnabled || !TrainingCropWidth.IsEnabled || !TryAddTrainingCrop(options) ||
            options["patchcore_crop_width"] is not 51 || options["patchcore_crop_height"] is not 37)
            throw new InvalidOperationException("U-Net Lite 학습 영역의 가로 또는 세로가 다릅니다.");
        TrainingCrop.IsChecked = false;
        ApplyMode();
    }

    private Task SelectTrainingModelAsync(string modelId)
    {
        updatingTraining = true;
        try { TrainingModel.SelectedValue = modelId; }
        finally { updatingTraining = false; }
        return RefreshTrainingFormAsync(modelId);
    }

    private async Task RefreshTrainingFormAsync(string? modelId = null)
    {
        var path = workspace.ProjectPath;
        if (path.Length == 0)
            return;
        int revision = ++trainingRevision;
        try
        {
            // Do not allow a click on Train to submit the previous model's options while loading.
            TrainingMode.ItemsSource = null;
            if (modelId is null)
                TrainingModel.ItemsSource = null;
            ApplyMode();
            var data = await workspace.RequestAsync("training_options", new { project_path = path, model_id = modelId });
            if (revision != trainingRevision || path != workspace.ProjectPath)
                return;
            updatingTraining = true;
            trainingProject = path;
            ModelSettings.DisplayFolder(Get(data, "weights_folder"));
            ProbeStatus.Text = "";
            TrainingAdvice.Visibility = workspace.DatasetTask == "segment" ? Visibility.Visible : Visibility.Collapsed;
            if (modelId is null)
            {
                TrainingModel.ItemsSource = data.GetProperty("models").EnumerateArray()
                    .Where(item => item.GetProperty("runnable").GetBoolean() &&
                        item.GetProperty("operation").GetString() == "train")
                    .Select(item => new ModelOption(Get(item, "model_id"), Get(item, "display_name"))).ToArray();
                TrainingModel.SelectedValue = Get(data, "model_id");
            }

            var defaults = data.GetProperty("defaults");
            if (modelId is null && workspace.DatasetTask == "segment")
            {
                TrainingCrop.IsChecked = Enabled(defaults, "patchcore_crop_enabled");
                TrainingCropWidth.Text = IntegerText(defaults, "patchcore_crop_width", 1024);
                TrainingCropHeight.Text = IntegerText(defaults, "patchcore_crop_height", 1024);
            }
            fixedInputSize = data.GetProperty("constraints").TryGetProperty("fixed_input_size", out var size) &&
                size.ValueKind == JsonValueKind.Number ? size.GetInt32() : null;
            recipeDefaults = defaults;
            NormalizeInput.SelectedValue = Get(defaults, "normalization_mode") == "train" ? "train" : "imagenet";
            recipeOverrides = [];
            TrainingMode.ItemsSource = data.GetProperty("modes").EnumerateArray()
                .Select(item => new ModeOption(Get(item, "id"), Get(item, "label"), Get(item, "help"),
                    item.GetProperty("requires_checkpoint").GetBoolean(), item.GetProperty("pretrained_asset"), item.GetProperty("capabilities"))).ToArray();
            TrainingMode.SelectedValue = Get(defaults, "training_mode");
            if (TrainingMode.SelectedIndex < 0)
                TrainingMode.SelectedIndex = 0;
            EpochsInput.Text = IntegerText(defaults, "epochs", 10);
            BatchInput.Text = IntegerText(defaults, "batch_size", 4);
            SizeInput.Text = IntegerText(defaults, "input_size", 224);
            ChannelInput.ItemsSource = data.GetProperty("input_channels").EnumerateArray().Select(item => item.GetInt32()).ToArray();
            ChannelInput.SelectedItem = int.Parse(IntegerText(defaults, "in_channels", 3), CultureInfo.InvariantCulture);
            if (ChannelInput.SelectedIndex < 0)
                ChannelInput.SelectedIndex = 0;
            string device = Get(defaults, "device");
            if (device.StartsWith("cuda:", StringComparison.Ordinal) &&
                !DeviceInput.Items.OfType<ComboBoxItem>().Any(item => Equals(item.Tag, device)))
                DeviceInput.Items.Add(new ComboBoxItem { Content = $"NVIDIA {device}", Tag = device });
            DeviceInput.SelectedValue = string.IsNullOrEmpty(device) ? "auto" : device;
            if (DeviceInput.SelectedIndex < 0)
                DeviceInput.SelectedIndex = 0;
            AmpInput.IsChecked = Enabled(defaults, "use_amp");
            UnetC2Psa.IsChecked = Enabled(defaults, "unet_c2psa");
            OriginalSize.IsChecked = Enabled(defaults, "original_size_training");
            PatchTraining.IsChecked = Enabled(defaults, "patch_training");
            CheckpointInput.Text = Get(defaults, "pretrained_weights");
            TeacherInput.Text = Get(defaults, "teacher_checkpoint");
            ApplyMode();
        }
        catch (Exception error)
        {
            if (revision == trainingRevision)
            {
                TrainingMode.ItemsSource = null;
                ApplyMode();
                TrainingHelp.Text = error.Message;
            }
        }
        finally
        {
            if (revision == trainingRevision)
                updatingTraining = false;
        }
    }

    private async void TrainingModelChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!updatingTraining && TrainingModel.SelectedItem is ModelOption model)
            await RefreshTrainingFormAsync(model.Id);
    }

    private void TrainingModeChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!updatingTraining && TrainingHelp is not null)
            ApplyMode();
    }

    private void ApplyMode()
    {
        var mode = TrainingMode.SelectedItem as ModeOption;
        bool patchcore = mode is not null && Enabled(mode.Capabilities, "patchcore");
        EpochsInput.IsEnabled = AmpInput.IsEnabled = !patchcore;
        TrainingHelp.Text = mode?.Help ?? "이 프로젝트에서 사용할 학습 모드를 확인하세요.";
        if (mode is not null && mode.Capabilities.TryGetProperty("best_choices", out var choices))
        {
            if (recipeOverrides.TryGetValue("selection_metric", out var chosen) &&
                !choices.EnumerateArray().Any(item => Get(item, "id") == chosen?.ToString()))
                recipeOverrides.Remove("selection_metric");
        }
        if (patchcore)
            TrainingHelp.Text = "고정된 백본으로 정상 이미지의 특징을 한 번 수집합니다. 학습 상세 설정에서 가중치 소스를 선택하세요.";
        bool localWeights = patchcore && recipeOverrides.TryGetValue("patchcore_weight_source", out var source)
            && source is "backbone" or "patchcore";
        if (!localWeights && mode is not null && mode.MissingAsset.Length != 0)
            TrainingHelp.Text += $" 가중치 준비 필요 · {mode.MissingAsset} (점검 또는 학습 시작 시 선택)";
        bool c2psa = mode is not null && Enabled(mode.Capabilities, "unet_c2psa");
        bool resume = mode is not null && Enabled(mode.Capabilities, "resume");
        UnetC2Psa.Visibility = c2psa && !resume ? Visibility.Visible : Visibility.Collapsed;
        if (c2psa && resume)
            TrainingHelp.Text += " C2PSA 설정은 체크포인트에서 복원합니다.";
        NormalizationPanel.Visibility = mode is not null && Enabled(mode.Capabilities, "domain_normalization")
            ? Visibility.Visible : Visibility.Collapsed;
        NormalizeInput.IsEnabled = mode is not null && !Enabled(mode.Capabilities, "resume");
        NormalizeNote.Text = !NormalizeInput.IsEnabled ? "계속 학습은 체크포인트의 정규화를 복원합니다."
            : "Train 통계에는 검증·시험 영상을 사용하지 않습니다. 패치 학습도 원본 한 장당 한 번 평가합니다.";
        OriginalSize.IsEnabled = mode is not null && Enabled(mode.Capabilities, "original_size_training");
        PatchTraining.IsEnabled = mode is not null && Enabled(mode.Capabilities, "patch_training");
        bool original = OriginalSize.IsEnabled && OriginalSize.IsChecked == true;
        SizeInput.IsEnabled = !original && fixedInputSize is null;
        if (mode is not null && fixedInputSize is int size)
        {
            SizeInput.Text = size.ToString(CultureInfo.InvariantCulture);
            if (!original)
                TrainingHelp.Text += $" 이 모델의 입력 크기는 {size} px로 고정됩니다.";
        }
        TrainingCropPanel.Visibility = mode is not null && workspace.DatasetTask == "segment"
            ? Visibility.Visible : Visibility.Collapsed;
        bool cropped = TrainingCrop.IsChecked == true;
        bool sam2 = mode is not null && Get(mode.Capabilities, "engine") == "sam2";
        TrainingCrop.IsEnabled = !sam2 || cropped;
        TrainingCropWidth.IsEnabled = TrainingCropHeight.IsEnabled = !sam2 && cropped;
        if (sam2)
            TrainingHelp.Text += cropped ? " SAM2 학습을 시작하려면 중앙 판정 영역 사용을 해제하세요." : " SAM2는 이미지 전체를 학습합니다.";
        CheckpointPanel.Visibility = mode?.RequiresCheckpoint == true ? Visibility.Visible : Visibility.Collapsed;
        TeacherPanel.Visibility = mode is not null && Enabled(mode.Capabilities, "distillation") ? Visibility.Visible : Visibility.Collapsed;
    }

    private void TrainingCropChanged(object sender, RoutedEventArgs e) => ApplyMode();

    private bool TryAddTrainingCrop(Dictionary<string, object?> options)
    {
        if (workspace.DatasetTask != "segment")
            return true;
        options["patchcore_crop_enabled"] = TrainingCrop.IsChecked == true;
        if (TrainingCrop.IsChecked != true)
            return true;
        if (TrainingMode.SelectedItem is ModeOption mode && Get(mode.Capabilities, "engine") == "sam2")
        {
            ApplyMode();
            TrainingCrop.Focus();
            return false;
        }
        try
        {
            // The worker verifies the bounds against each training image and its paired mask.
            var crop = CenterCropManifest.Parse(TrainingCropWidth.Text, TrainingCropHeight.Text, int.MaxValue, int.MaxValue);
            options["patchcore_crop_width"] = crop.Width;
            options["patchcore_crop_height"] = crop.Height;
            return true;
        }
        catch (ArgumentException error)
        {
            TrainingHelp.Text = error.Message;
            TrainingCropWidth.Focus();
            return false;
        }
    }

    private void OriginalSizeChanged(object sender, RoutedEventArgs e)
    {
        if (OriginalSize.IsChecked == true)
            PatchTraining.IsChecked = false;
        ApplyMode();
    }

    private void PatchTrainingChanged(object sender, RoutedEventArgs e)
    {
        if (PatchTraining.IsChecked == true)
            OriginalSize.IsChecked = false;
        ApplyMode();
    }

    private async void OpenTrainingAdvice(object sender, RoutedEventArgs e)
    {
        if (workspace.DatasetTask != "segment" || recipeDefaults.ValueKind != JsonValueKind.Object ||
            TrainingModel.SelectedItem is not ModelOption model || TrainingMode.SelectedItem is not ModeOption mode)
            return;
        try
        {
            if (Dataset.IsDirty)
                await Dataset.SaveAnnotationAsync();
            if (Dataset.IsDirty)
                return;
            if (!int.TryParse(SizeInput.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int size) || size < 1)
                throw new InvalidOperationException("입력 크기를 양의 정수로 입력하세요.");

            var draft = new Dictionary<string, object?>
            {
                ["model_id"] = model.Id, ["training_mode"] = mode.Id, ["input_size"] = size,
                ["patch_training"] = PatchTraining.IsEnabled && PatchTraining.IsChecked == true,
                ["original_size_training"] = OriginalSize.IsEnabled && OriginalSize.IsChecked == true,
            };
            if (!TryAddTrainingCrop(draft))
                return;
            AddAdviceOptions(draft);
            JsonElement advice = await ReadTrainingAdviceAsync(draft);
            if (!Enabled(advice, "ok"))
            {
                MessageBox.Show(this, Get(advice, "message"), "데이터에 맞게 자동 설정");
                return;
            }
            await ShowTrainingAdviceAsync(advice, model, mode);
        }
        catch (Exception error) { TrainingHelp.Text = error.Message; }
    }

    private void AddAdviceOptions(Dictionary<string, object?> draft)
    {
        foreach (var key in new[] { "patch_scale", "class_weights", "segmentation_loss" })
            if (recipeOverrides.TryGetValue(key, out var value))
                draft[key] = value;
            else if (recipeDefaults.ValueKind == JsonValueKind.Object && recipeDefaults.TryGetProperty(key, out var fallback))
                draft[key] = fallback;
    }

    private async Task<JsonElement> ReadTrainingAdviceAsync(Dictionary<string, object?> draft)
    {
        var job = await workspace.RunWorkspaceJobAsync(new
        {
            kind = "training_advice", project_path = workspace.ProjectPath, project_digest = workspace.DatasetDigest, draft
        }, "학습용 정답에서 결함 크기 확인 중");
        return job.Output;
    }

    private async Task ShowTrainingAdviceAsync(JsonElement advice, ModelOption model, ModeOption mode)
    {
        var dialog = new TrainingAdviceWindow(advice, TrainingModel.ItemsSource is ModelOption[] models
            ? models.ToDictionary(item => item.Id, item => item.Name) : new Dictionary<string, string>()) { Owner = this };
        if (dialog.ShowDialog() == true)
            await ApplyTrainingAdvice(dialog.Selection, model, mode);
    }

    private async Task<bool> ConfirmTrainingResolutionAsync(ModelOption model, ModeOption mode,
        Dictionary<string, object?> options)
    {
        if (workspace.DatasetTask != "segment" || options["original_size_training"] is true)
            return true;
        try
        {
            var draft = options.Where(pair => pair.Key is "model_id" or "training_mode" or "input_size" or
                    "patch_training" or "original_size_training" or "patchcore_crop_enabled" or
                    "patchcore_crop_width" or "patchcore_crop_height")
                .ToDictionary(pair => pair.Key, pair => pair.Value);
            AddAdviceOptions(draft);
            if (options["patch_training"] is true &&
                draft.TryGetValue("patch_scale", out var scale) && JsonSerializer.SerializeToElement(scale).GetDouble() >= 1.0)
                return true;

            var path = workspace.ProjectPath;
            var revision = trainingRevision;
            JsonElement advice = await ReadTrainingAdviceAsync(draft);
            if (workspace.ProjectPath != path || trainingRevision != revision || Dataset.IsDirty ||
                (!smokeTest && Navigation.SelectedIndex != 2))
                return false;
            if (!Enabled(advice, "ok")) // Unlabelled train images are valid background samples.
                return true;
            var risk = advice.GetProperty("risk");
            int lost = risk.GetProperty("lost").GetInt32();
            if (lost == 0 || smokeTest)
                return true;

            var body = new StackPanel { Margin = new Thickness(20) };
            var warning = new Window { Title = "미세 결함 축소 확인", Owner = this, Content = body,
                WindowStartupLocation = WindowStartupLocation.CenterOwner, Width = 495,
                SizeToContent = SizeToContent.Height, ResizeMode = ResizeMode.NoResize };
            body.Children.Add(new TextBlock { TextWrapping = TextWrapping.Wrap,
                Text = $"학습용 결함 {risk.GetProperty("regions").GetInt32():N0}개 중 {lost:N0}개는 " +
                       "현재 설정으로 줄이면 예상 굵기가 1픽셀 미만입니다. 가는 결함이 배경에 섞일 수 있습니다." });
            var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right,
                Margin = new Thickness(0, 18, 0, 0) };
            body.Children.Add(buttons);
            buttons.Children.Add(new Button { Content = "취소", IsCancel = true });
            var proceed = new Button { Content = "그대로 학습", Margin = new Thickness(8, 0, 8, 0) };
            var review = new Button { Content = "추천 설정 보기", IsDefault = true };
            buttons.Children.Add(proceed);
            buttons.Children.Add(review);
            bool showAdvice = false;
            proceed.Click += (_, _) => warning.DialogResult = true;
            review.Click += (_, _) => { showAdvice = true; warning.DialogResult = false; };
            if (warning.ShowDialog() == true)
                return true;
            if (showAdvice)
                await ShowTrainingAdviceAsync(advice, model, mode);
            return false;
        }
        catch (OperationCanceledException) { return false; }
        catch (Exception error)
        {
            TrainingHelp.Text = error.Message;
            if (smokeTest) throw;
            return false;
        }
    }

    private async Task ApplyTrainingAdvice(IReadOnlyDictionary<string, JsonElement> values, ModelOption model, ModeOption mode)
    {
        var previous = new { Epochs = EpochsInput.Text, Batch = BatchInput.Text, Size = SizeInput.Text,
            Channel = ChannelInput.SelectedItem, Device = DeviceInput.SelectedValue, Amp = AmpInput.IsChecked,
            Original = OriginalSize.IsChecked, Patch = PatchTraining.IsChecked, Checkpoint = CheckpointInput.Text,
            Teacher = TeacherInput.Text, Recipe = recipeOverrides };
        if (values.TryGetValue("model_id", out var id) && id.GetString() is { } modelId && modelId != model.Id)
        {
            if (TrainingModel.ItemsSource is not ModelOption[] models || !models.Any(item => item.Id == modelId))
                throw new InvalidOperationException("추천 모델을 현재 프로젝트에서 선택할 수 없습니다.");
            await SelectTrainingModelAsync(modelId);
            if (TrainingModel.SelectedValue as string != modelId || TrainingMode.SelectedItem is not ModeOption)
                return;
        }
        var targetMode = values.TryGetValue("training_mode", out var selectedMode) ? selectedMode.GetString() : mode.Id;
        if (TrainingMode.ItemsSource is ModeOption[] modes && modes.Any(item => item.Id == targetMode))
            TrainingMode.SelectedValue = targetMode;

        EpochsInput.Text = previous.Epochs;
        BatchInput.Text = previous.Batch;
        SizeInput.Text = values.TryGetValue("input_size", out var size) ? size.ToString() : previous.Size;
        if (ChannelInput.Items.Contains(previous.Channel))
            ChannelInput.SelectedItem = previous.Channel;
        DeviceInput.SelectedValue = previous.Device;
        AmpInput.IsChecked = previous.Amp;
        CheckpointInput.Text = previous.Checkpoint;
        TeacherInput.Text = previous.Teacher;
        OriginalSize.IsChecked = previous.Original;
        PatchTraining.IsChecked = previous.Patch;
        if (values.TryGetValue("patch_training", out var patch))
        {
            PatchTraining.IsChecked = patch.GetBoolean();
            if (PatchTraining.IsChecked == true)
                OriginalSize.IsChecked = false;
        }
        recipeOverrides = previous.Recipe;
        foreach (var key in new[] { "patch_scale", "class_weights", "segmentation_loss" })
            if (values.TryGetValue(key, out var value))
                recipeOverrides[key] = value;
        ApplyMode();
        TrainingHelp.Text += $" 자동 설정 {values.Count}개를 적용했습니다.";
    }

    private TrainingRecipeWindow? CreateRecipeWindow()
    {
        if (recipeDefaults.ValueKind != JsonValueKind.Object ||
            TrainingModel.SelectedItem is not ModelOption model || TrainingMode.SelectedItem is not ModeOption mode)
            return null;
        return new TrainingRecipeWindow(recipeDefaults, mode.Capabilities, recipeOverrides,
            workspace.DatasetTask, model.Id, PatchTraining.IsChecked == true) { Owner = this };
    }

    private void OpenRecipe(object sender, RoutedEventArgs e)
    {
        if (CreateRecipeWindow() is { } window && window.ShowDialog() == true)
        {
            recipeOverrides = window.Values;
            ApplyMode();
        }
    }

    private void ChooseCheckpoint(object sender, RoutedEventArgs e) => ChooseWeight(CheckpointInput);
    private void ChooseTeacher(object sender, RoutedEventArgs e) => ChooseWeight(TeacherInput);

    private void ChooseWeight(TextBox target)
    {
        var picker = new OpenFileDialog { Filter = "가중치|*.pt;*.pth;*.safetensors;*.tar|모든 파일|*.*" };
        if (ModelSettings.WeightFolder.Length > 0)
            picker.InitialDirectory = ModelSettings.WeightFolder;
        if (picker.ShowDialog(this) == true)
            target.Text = picker.FileName;
    }

    private static string Get(JsonElement values, string key) =>
        values.TryGetProperty(key, out var entry) && entry.ValueKind == JsonValueKind.String ? entry.GetString() ?? "" : "";

    private static bool Enabled(JsonElement values, string key) =>
        values.TryGetProperty(key, out var entry) && entry.ValueKind == JsonValueKind.True;

    private static string IntegerText(JsonElement values, string key, int fallback) =>
        (values.TryGetProperty(key, out var entry) && entry.TryGetInt32(out int value) ? value : fallback)
            .ToString(CultureInfo.InvariantCulture);
}
