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
            TrainingHelp.Text += $" 사전학습 파일 필요 · {mode.MissingAsset}";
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
