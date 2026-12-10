using System.Globalization;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class MainWindow
{
    private sealed record ModelOption(string Id, string Name);
    private sealed record ModeOption(string Id, string Name, string Help, bool RequiresCheckpoint, string MissingAsset, JsonElement Capabilities);
    private string trainingProject = "";
    private bool updatingTraining;
    private int trainingRevision;
    private JsonElement recipeDefaults;
    private Dictionary<string, object?> recipeOverrides = [];

    internal async Task VerifyTrainingFormAsync()
    {
        await RefreshTrainingFormAsync();
        updatingTraining = true;
        TrainingModel.SelectedValue = "unet_lite";
        updatingTraining = false;
        await RefreshTrainingFormAsync("unet_lite");
        if (TrainingModel.SelectedValue as string != "unet_lite" ||
            TrainingMode.ItemsSource is not ModeOption[] options ||
            !options.Any(mode => mode.Id == "builtin_scratch") ||
            options.Any(mode => mode.Id == "builtin_finetune"))
            throw new InvalidOperationException("U-Net Lite 모델 및 학습 모드가 현재 엔진과 다릅니다.");
    }

    private async Task RefreshTrainingFormAsync(string? modelId = null)
    {
        var path = workspace.ProjectPath;
        if (path.Length == 0)
            return;
        int revision = ++trainingRevision;
        try
        {
            var data = await workspace.RequestAsync("training_options", new { project_path = path, model_id = modelId });
            if (revision != trainingRevision || path != workspace.ProjectPath)
                return;
            updatingTraining = true;
            trainingProject = path;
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
            recipeDefaults = defaults;
            recipeOverrides = [];
            TrainingMode.ItemsSource = data.GetProperty("modes").EnumerateArray()
                .Select(item => new ModeOption(Get(item, "id"), Get(item, "label"), Get(item, "help"),
                    item.GetProperty("requires_checkpoint").GetBoolean(), MissingAsset(item), item.GetProperty("capabilities"))).ToArray();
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
        {
            TrainingMode.ItemsSource = null;
            ApplyMode();
            await RefreshTrainingFormAsync(model.Id);
        }
    }

    private void TrainingModeChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!updatingTraining && TrainingHelp is not null)
            ApplyMode();
    }

    private void ApplyMode()
    {
        var mode = TrainingMode.SelectedItem as ModeOption;
        TrainingHelp.Text = mode?.Help ?? "이 프로젝트에서 사용할 학습 모드를 확인하세요.";
        if (mode is not null && mode.MissingAsset.Length != 0)
            TrainingHelp.Text += $" 사전학습 파일이 없으면 학습을 시작할 때 자동으로 받습니다 · {mode.MissingAsset}";
        OriginalSize.IsEnabled = mode is not null && Enabled(mode.Capabilities, "original_size_training");
        PatchTraining.IsEnabled = mode is not null && Enabled(mode.Capabilities, "patch_training");
        SizeInput.IsEnabled = OriginalSize.IsChecked != true || !OriginalSize.IsEnabled;
        CheckpointPanel.Visibility = mode?.RequiresCheckpoint == true ? Visibility.Visible : Visibility.Collapsed;
        TeacherPanel.Visibility = mode is not null && Enabled(mode.Capabilities, "distillation") ? Visibility.Visible : Visibility.Collapsed;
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
            foreach (var key in new[] { "patch_scale", "class_weights", "segmentation_loss", "patchcore_crop_enabled",
                                        "patchcore_crop_width", "patchcore_crop_height" })
                if (recipeOverrides.TryGetValue(key, out var value))
                    draft[key] = value;
                else if (recipeDefaults.TryGetProperty(key, out var fallback))
                    draft[key] = fallback;

            var job = await workspace.RunWorkspaceJobAsync(new
            {
                kind = "training_advice", project_path = workspace.ProjectPath, draft
            }, "데이터셋 결함 크기 분석 중");
            if (job.Status == "cancelled")
                return;
            if (!Enabled(job.Output, "ok"))
            {
                MessageBox.Show(this, Get(job.Output, "message"), "데이터에 맞게 자동 설정");
                return;
            }

            var dialog = new TrainingAdviceWindow(job.Output, TrainingModel.ItemsSource is ModelOption[] models
                ? models.ToDictionary(item => item.Id, item => item.Name) : new Dictionary<string, string>()) { Owner = this };
            if (dialog.ShowDialog() != true)
                return;
            await ApplyTrainingAdvice(dialog.Selection, model, mode);
        }
        catch (Exception error) { TrainingHelp.Text = error.Message; }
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
            updatingTraining = true;
            try { TrainingModel.SelectedValue = modelId; }
            finally { updatingTraining = false; }
            await RefreshTrainingFormAsync(modelId);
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

    private void OpenRecipe(object sender, RoutedEventArgs e)
    {
        if (recipeDefaults.ValueKind != JsonValueKind.Object ||
            TrainingModel.SelectedItem is not ModelOption model || TrainingMode.SelectedItem is not ModeOption mode)
            return;
        var window = new TrainingRecipeWindow(recipeDefaults, mode.Capabilities, recipeOverrides,
            workspace.DatasetTask, model.Id, PatchTraining.IsChecked == true) { Owner = this };
        if (window.ShowDialog() == true)
            recipeOverrides = window.Values;
    }

    private void ChooseCheckpoint(object sender, RoutedEventArgs e) => ChooseWeight(CheckpointInput);
    private void ChooseTeacher(object sender, RoutedEventArgs e) => ChooseWeight(TeacherInput);

    private void ChooseWeight(TextBox target)
    {
        var picker = new OpenFileDialog { Filter = "가중치|*.pt;*.pth;*.safetensors;*.tar|모든 파일|*.*" };
        if (picker.ShowDialog(this) == true)
            target.Text = picker.FileName;
    }

    private static string MissingAsset(JsonElement mode)
    {
        var asset = mode.GetProperty("pretrained_asset");
        return asset.ValueKind == JsonValueKind.Object && Get(asset, "status") == "missing" ? Get(asset, "file") : "";
    }

    private static string Get(JsonElement values, string key) =>
        values.TryGetProperty(key, out var entry) && entry.ValueKind == JsonValueKind.String ? entry.GetString() ?? "" : "";

    private static bool Enabled(JsonElement values, string key) =>
        values.TryGetProperty(key, out var entry) && entry.ValueKind == JsonValueKind.True;

    private static string IntegerText(JsonElement values, string key, int fallback) =>
        (values.TryGetProperty(key, out var entry) && entry.TryGetInt32(out int value) ? value : fallback)
            .ToString(CultureInfo.InvariantCulture);
}
