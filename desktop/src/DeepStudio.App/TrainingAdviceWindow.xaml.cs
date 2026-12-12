using System.Text.Json;
using System.Windows;
using System.Windows.Controls;

namespace DeepStudio.App;

public partial class TrainingAdviceWindow : Window
{
    private readonly bool sam2;
    private sealed record Row(string Key, string Name, string Current, string Proposed, string Reason, JsonElement Value)
    {
        public bool Apply { get; set; }
    }

    private static readonly (string Key, string Name)[] Fields =
    [
        ("patch_training", "패치 학습"), ("patch_scale", "패치 배율"), ("input_size", "입력 크기"),
        ("model_id", "모델"), ("training_mode", "학습 방식"), ("segmentation_loss", "분할 손실"),
        ("class_weights", "클래스 가중치")
    ];
    internal IReadOnlyDictionary<string, JsonElement> Selection { get; private set; } =
        new Dictionary<string, JsonElement>();

    internal TrainingAdviceWindow(JsonElement advice, IReadOnlyDictionary<string, string> models)
    {
        InitializeComponent();
        var stats = advice.GetProperty("stats");
        var risk = advice.GetProperty("risk");
        var area = stats.GetProperty("area");
        Summary.Text = $"이미지 {stats.GetProperty("images")}장 · 결함 영역 {stats.GetProperty("regions")}개 · 판정 영역 {area[0]}×{area[1]}px\n" +
                       $"결함 폭 하위 10% {stats.GetProperty("thin_px").GetDouble():F1}px · 정답 결함 픽셀 비율 {stats.GetProperty("defect_share").GetDouble():P2}\n" +
                       $"현재 학습 크기로 환산하면 {risk.GetProperty("lost")}개가 1px보다 가늘어집니다.";
        if (stats.TryGetProperty("compute", out var compute))
        {
            var size = compute.GetProperty("size");
            Summary.Text += $"\n추천 설정 추론 영역 {size[0]}×{size[1]}px · 전체 축소 대비 계산량 약 {compute.GetProperty("vs_resize")}배.";
        }
        var byClass = stats.GetProperty("per_class").EnumerateObject().Select(item =>
            $"{item.Name} {item.Value.GetProperty("regions")}개 ({item.Value.GetProperty("thin_px").GetDouble():F1}px)");
        Summary.Text += "\n클래스별 영역과 하위 10% 결함 폭 · " + string.Join(", ", byClass);
        Notes.Text = string.Join(Environment.NewLine, advice.GetProperty("notes").EnumerateArray().Select(item => item.GetString()));
        var proposals = advice.GetProperty("settings");
        var current = advice.GetProperty("current");
        sam2 = current.GetProperty("training_mode").GetString()?.StartsWith("sam2_", StringComparison.Ordinal) == true;
        if (sam2)
            Notes.Text = "SAM2의 입력 크기, 패치, 손실, 클래스 가중치는 개별 변경할 수 없습니다. 추천 모델을 함께 선택하세요.\n" + Notes.Text;
        var reasons = advice.GetProperty("reasons");
        Groups.ItemsSource = Fields.Where(item => proposals.TryGetProperty(item.Key, out _)).Select(item =>
        {
            var value = proposals.GetProperty(item.Key);
            var before = item.Key switch
            {
                "segmentation_loss" when sam2 => "BCE + Dice",
                "class_weights" or "patch_scale" when sam2 => "미적용",
                _ => Format(item.Key, current.GetProperty(item.Key), models)
            };
            var after = Format(item.Key, value, models);
            string reason = reasons.TryGetProperty(item.Key, out var description) ? description.GetString() ?? "" : "";
            return new Row(item.Key, item.Name, before, after, reason, value) { Apply = before != after };
        }).ToArray();
    }

    private static string Format(string key, JsonElement value, IReadOnlyDictionary<string, string> models) => key switch
    {
        "patch_training" => value.GetBoolean() ? "사용" : "사용 안 함",
        "patch_scale" => value.GetDouble().ToString("P0"),
        "input_size" => $"{value}px",
        "model_id" => models.TryGetValue(value.GetString() ?? "", out var label) ? label : value.ToString(),
        "training_mode" when value.GetString() == "builtin_finetune" => "사전학습 가중치 사용",
        "segmentation_loss" when value.GetString() == "ce_dice" => "CE + Dice",
        "class_weights" when value.GetString() == "sqrt" => "Sqrt",
        _ => value.ToString()
    };

    private void Apply(object sender, RoutedEventArgs e)
    {
        Groups.CommitEdit(DataGridEditingUnit.Cell, true);
        Groups.CommitEdit(DataGridEditingUnit.Row, true);
        Selection = Groups.Items.Cast<Row>().Where(item => item.Apply).ToDictionary(item => item.Key, item => item.Value);
        if (sam2 && Selection.Count > 0 && !Selection.ContainsKey("model_id"))
        {
            MessageBox.Show(this, "추천 설정을 적용하려면 모델 항목도 선택하세요. SAM2를 유지하려면 취소를 누르세요.", Title);
            return;
        }
        DialogResult = true;
    }
}
