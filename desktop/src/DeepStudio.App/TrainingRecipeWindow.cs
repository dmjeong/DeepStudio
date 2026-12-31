using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

internal sealed class TrainingRecipeWindow : Window
{
    private sealed record BestChoice(string Id, string Label, string Description);
    private sealed record Field(string Key, Control Input, JsonValueKind Kind, string Group);
    private readonly StackPanel form = new();
    private readonly TextBlock validation = new() { Margin = new Thickness(0, 8, 0, 4) };
    private readonly List<Field> fields = [];
    private readonly JsonElement defaults;
    private readonly JsonElement capabilities;
    private readonly IReadOnlyDictionary<string, object?> changes;
    internal Dictionary<string, object?> Values { get; private set; } = [];
    internal IEnumerable<string> EditableKeys => fields.Select(entry => entry.Key);
    internal IReadOnlyList<string> BestKeys { get; private set; } = [];

    internal TrainingRecipeWindow(JsonElement defaults, JsonElement capabilities, IReadOnlyDictionary<string, object?> changes,
                                  string task, string model, bool patches)
    {
        this.defaults = defaults;
        this.capabilities = capabilities;
        this.changes = changes;
        Title = "DeepStudio · 학습 상세 설정";
        Width = 610; Height = 720; MinHeight = 440;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        var root = new DockPanel { Margin = new Thickness(16) };
        var footer = new StackPanel();
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right };
        buttons.Children.Add(new Button { Content = "취소", IsCancel = true, Margin = new Thickness(0, 0, 8, 0) });
        var apply = new Button { Content = "적용", IsDefault = true };
        apply.Click += Accept;
        buttons.Children.Add(apply);
        footer.Children.Add(validation); footer.Children.Add(buttons);
        DockPanel.SetDock(footer, Dock.Bottom); root.Children.Add(footer);
        root.Children.Add(new ScrollViewer { Content = form, VerticalScrollBarVisibility = ScrollBarVisibility.Auto });
        Content = root;

        bool patchcore = Capable("patchcore");
        bool sam2 = capabilities.TryGetProperty("engine", out var engine) && engine.GetString() == "sam2";
        Header(patchcore ? "PatchCore" : sam2 ? "SAM2 학습 설정" : "학습 레시피");
        if (patchcore)
            AddPatchCore();
        else if (sam2)
        {
            form.Children.Add(new TextBlock
            {
                Text = "이미지 인코더를 고정하고 프롬프트 인코더와 마스크 디코더를 학습합니다. " +
                       "옵티마이저는 AdamW, 손실은 BCE + Dice로 고정됩니다. 검증 Prompt Dice가 가장 높은 모델을 저장합니다.",
                Margin = new Thickness(0, 0, 0, 8)
            });
        }
        else
        {
            Choices("optimizer", "옵티마이저", "adamw", "adam", "sgd");
            Choices("scheduler", "스케줄러", "cosine", "step", "none");
        }
        if (!patchcore)
        {
            Add("learning_rate", "기준 학습률"); Add("weight_decay", "Weight decay");
        }
        if (!sam2 && !patchcore)
        {
            Add("warmup_epochs", "워밍업 에폭"); Add("early_stop_patience", "조기 종료 대기 에폭");
            AddBestChoices();
            if (task == "classify")
                Add("label_smoothing", "라벨 스무딩");
            if (task is "classify" or "segment")
                Choices("class_weights", "클래스 가중치", "none", "balanced", "sqrt");
            if (task == "segment")
                Choices("segmentation_loss", "분할 손실", "ce_dice", "ce");
            if (model == "mask2former_swin_small") Add("mask2former_num_queries", "Mask2Former 마스크 후보 수");
            Add("freeze_backbone", "백본 고정"); Add("backbone_lr_mult", "백본 학습률 배수");
        }

        if (capabilities.TryGetProperty("augmentation", out var supported) && supported.GetArrayLength() > 0)
        {
            Header("데이터 증강");
            var labels = new Dictionary<string, string>
            {
                ["horizontal_flip"] = "좌우 반전 확률", ["vertical_flip"] = "상하 반전 확률",
                ["rotation"] = "회전 각도", ["color_jitter"] = "색상 변화", ["mixup_alpha"] = "MixUp α", ["mosaic"] = "Mosaic",
            };
            foreach (var item in supported.EnumerateArray())
                if (item.GetString() is string key && labels.TryGetValue(key, out var display))
                    Add(key, display, "augmentation");
        }
        if (patches && Capable("patch_training"))
        {
            Header("패치 학습");
            Add("patches_per_image", "이미지당 패치 수 (0 = 자동)"); Add("patch_scale", "패치 해상도 배율");
            if (Capable("small_object_coverage")) Add("small_object_coverage", "작은 객체 보강");
        }
        if (Capable("detection_foreground_supervision")) Add("detection_foreground_supervision", "전경 학습 보강");
        if (Capable("distillation"))
        {
            Header("증류");
            Add("distillation_alpha", "교사 손실 비중"); Add("distillation_temperature", "온도");
        }
        if (Capable("layer_debug"))
        {
            Header("레이어 관찰 · auto는 합성곱과 선형층 중 최대 8개");
            Add("layer_debug_enabled", "레이어 관찰 사용"); Add("layer_debug_patterns", "관찰 레이어 패턴");
            Add("layer_debug_batches", "에폭마다 관찰할 학습 배치 수 (1~10)");
        }
    }

    private void AddBestChoices()
    {
        if (!capabilities.TryGetProperty("best_choices", out var items)) return;
        var choices = items.EnumerateArray().Select(item => new BestChoice(
            item.GetProperty("id").GetString()!, item.GetProperty("label").GetString()!,
            item.GetProperty("description").GetString()!)).ToArray();
        if (choices.Length == 0) return;
        BestKeys = choices.Select(item => item.Id).ToArray();
        var description = new TextBlock { Text = choices[0].Description, TextWrapping = TextWrapping.Wrap,
            Margin = new Thickness(0, 3, 0, 8) };
        if (choices.Length > 1)
        {
            string? current = Value("selection_metric", "").GetString();
            var combo = new ComboBox { DisplayMemberPath = "Label", SelectedValuePath = "Id", ItemsSource = choices };
            combo.SelectionChanged += (_, _) =>
            {
                if (combo.SelectedItem is BestChoice choice)
                    description.Text = choice.Description;
            };
            combo.SelectedItem = choices.FirstOrDefault(x => x.Id == current) ?? choices[0];
            AddRow("selection_metric", "Best 기준", combo, JsonValueKind.String, "");
        }
        form.Children.Add(description);
    }

    private void AddPatchCore()
    {
        var source = Choices("patchcore_weight_source", "가중치 소스", "imagenet", "backbone", "patchcore");
        if (source is null)
            return;
        var weights = new TextBox();
        var weightRow = AddRow("patchcore_weights", "로컬 가중치", weights, JsonValueKind.String, "", picker: true);
        var append = new CheckBox { VerticalAlignment = VerticalAlignment.Center };
        AddRow("patchcore_append", "메모리 뱅크 이어서 추가", append, JsonValueKind.False, "");
        var initial = source.SelectedItem;
        void UpdateSource()
        {
            bool original = Equals(source.SelectedItem, initial);
            weightRow.IsEnabled = source.SelectedItem is "backbone" or "patchcore";
            weights.Text = original && weightRow.IsEnabled ? Value("patchcore_weights", "").GetString() ?? "" : "";
            append.IsEnabled = source.SelectedItem is "patchcore";
            append.IsChecked = original && append.IsEnabled && Value("patchcore_append", "").ValueKind == JsonValueKind.True;
        }
        source.SelectionChanged += (_, _) => UpdateSource();
        UpdateSource();
        Add("patchcore_sampling_ratio", "코어셋 비율"); Add("patchcore_n_neighbors", "이웃 수");
        Add("patchcore_max_candidates", "후보 수 한도"); Add("patchcore_max_memory_bank", "메모리 뱅크 한도");
        Add("patchcore_seed", "시드"); Add("patchcore_augmentation_views", "정상 증강 반복 (0~10)");
        Add("patchcore_crop_enabled", "중앙 판정 영역 사용"); Add("patchcore_crop_width", "판정 영역 가로");
        Add("patchcore_crop_height", "판정 영역 세로");
    }

    private bool Capable(string key) => capabilities.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.True;

    private void Header(string title) => form.Children.Add(new TextBlock { Text = title, FontSize = 16,
        FontWeight = FontWeights.SemiBold, Margin = new Thickness(0, 12, 0, 4) });

    private JsonElement Value(string key, string group)
    {
        object? overrideValue = null;
        if (group.Length == 0)
            changes.TryGetValue(key, out overrideValue);
        else if (changes.TryGetValue(group, out var entries) && entries is Dictionary<string, object?> values)
            values.TryGetValue(key, out overrideValue);
        if (overrideValue is not null) return JsonSerializer.SerializeToElement(overrideValue);
        var parent = group.Length == 0 ? defaults : defaults.GetProperty(group);
        return parent.TryGetProperty(key, out var item) ? item : default;
    }

    private ComboBox? Choices(string key, string label, params string[] choices)
    {
        var value = Value(key, "");
        if (value.ValueKind != JsonValueKind.String) return null;
        string current = value.GetString() ?? "";
        var combo = new ComboBox { ItemsSource = choices.Contains(current) ? choices : choices.Append(current).ToArray(),
            SelectedItem = current };
        AddRow(key, label, combo, value.ValueKind, "");
        return combo;
    }

    private void Add(string key, string label, string group = "")
    {
        var value = Value(key, group);
        if (value.ValueKind == JsonValueKind.Undefined) return;
        if (value.ValueKind is JsonValueKind.True or JsonValueKind.False)
        {
            AddRow(key, label, new CheckBox { IsChecked = value.GetBoolean(), VerticalAlignment = VerticalAlignment.Center },
                value.ValueKind, group);
            return;
        }
        var text = new TextBox { Text = value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : value.GetRawText() };
        AddRow(key, label, text, value.ValueKind, group);
    }

    private DockPanel AddRow(string key, string label, Control control, JsonValueKind kind, string group, bool picker = false)
    {
        var row = new DockPanel { Margin = new Thickness(0, 3, 0, 3) };
        var caption = new TextBlock { Text = label, Width = 190, VerticalAlignment = VerticalAlignment.Center };
        DockPanel.SetDock(caption, Dock.Left); row.Children.Add(caption);
        System.Windows.Automation.AutomationProperties.SetName(control, label);
        if (picker && control is TextBox text)
        {
            var button = new Button { Content = "파일 선택" };
            button.Click += (_, _) => { var dialog = new OpenFileDialog(); if (dialog.ShowDialog(this) == true) text.Text = dialog.FileName; };
            DockPanel.SetDock(button, Dock.Right); row.Children.Add(button);
        }
        row.Children.Add(control); form.Children.Add(row);
        fields.Add(new(key, control, kind, group));
        return row;
    }

    private void Accept(object sender, RoutedEventArgs e)
    {
        var values = new Dictionary<string, object?>();
        foreach (var field in fields)
        {
            object? value;
            bool valid = true;
            switch (field.Input)
            {
                case CheckBox check: value = check.IsChecked == true; break;
                case ComboBox combo:
                    value = field.Key == "selection_metric" ? combo.SelectedValue : combo.SelectedItem;
                    valid = value is string;
                    break;
                case TextBox text when field.Kind == JsonValueKind.Number:
                    var initial = field.Group.Length == 0 ? defaults.GetProperty(field.Key) : defaults.GetProperty(field.Group).GetProperty(field.Key);
                    if (initial.TryGetInt32(out _) && !initial.GetRawText().Contains('.'))
                    {
                        valid = int.TryParse(text.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int integer);
                        value = integer;
                    }
                    else
                    {
                        valid = double.TryParse(text.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double number) && double.IsFinite(number);
                        value = number;
                    }
                    break;
                case TextBox text:
                    value = text.Text.Trim();
                    if (field.Key == "patchcore_weights" && text.IsEnabled)
                        valid = Path.IsPathFullyQualified((string)value) && File.Exists((string)value);
                    break;
                default: value = null; valid = false; break;
            }
            if (!valid)
            {
                validation.Text = $"{System.Windows.Automation.AutomationProperties.GetName(field.Input)} 값을 확인하세요.";
                field.Input.BringIntoView();
                field.Input.Focus();
                return;
            }
            if (field.Group.Length == 0)
                values[field.Key] = value;
            else
            {
                if (!values.TryGetValue(field.Group, out var list))
                    values[field.Group] = list = new Dictionary<string, object?>();
                ((Dictionary<string, object?>)list!)[field.Key] = value;
            }
        }
        if (values.GetValueOrDefault("small_object_coverage") is true &&
            values.GetValueOrDefault("patches_per_image") is not (>= 1 and <= 256))
        {
            validation.Text = "작은 객체 보강을 사용하려면 이미지당 패치 수를 1~256으로 지정하세요.";
            return;
        }
        Values = values;
        DialogResult = true;
    }
}
