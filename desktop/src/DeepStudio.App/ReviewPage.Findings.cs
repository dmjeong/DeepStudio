using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace DeepStudio.App;

public partial class ReviewPage
{
    private sealed record Finding(int Rank, string Name, double? Score, int? Area, Point[] Outline)
    {
        public string ScoreText => Score.HasValue ? $"{Score:0.0%}" : "—";
        public string Geometry
        {
            get
            {
                var size = Outline.Length == 4
                    ? $"{(Outline[1] - Outline[0]).Length:0.#}×{(Outline[2] - Outline[1]).Length:0.#} px" : "";
                return Area.HasValue ? $"{Area:N0} px²" + (size.Length > 0 ? $"  ·  {size}" : "") : size;
            }
        }
        public Point Center => new(Outline.Average(p => p.X), Outline.Average(p => p.Y));
        public string Tooltip => $"{Name}  ·  {ScoreText}" + (Outline.Length == 4
            ? $"\n{Geometry}\n왼쪽 위  ({Outline.Min(p => p.X):0.#}, {Outline.Min(p => p.Y):0.#})" : "");
    }

    private sealed record FindingSet(string Mode, Finding[] Items, int Omitted);

    private static FindingSet ReadFindings(JsonElement image)
    {
        if (!image.TryGetProperty("findings", out var set)) return new("image", [], 0);
        var items = set.GetProperty("items").EnumerateArray().Select((item, i) =>
        {
            var xy = item.GetProperty("outline").EnumerateArray().Select(n => n.GetDouble()).ToArray();
            Point[] points = xy.Length == 8 && xy.All(double.IsFinite)
                ? [new(xy[0], xy[1]), new(xy[2], xy[3]), new(xy[4], xy[5]), new(xy[6], xy[7])] : [];
            return new Finding(i + 1, Text(item, "name"), Number(item, "score"), (int?)Number(item, "area"), points);
        }).ToArray();
        return new(Text(set, "mode"), items, set.GetProperty("omitted").GetInt32());
    }

    private void ClearFindings()
    {
        FindingList.ItemsSource = null;
        FindingTitle.Text = FindingSummary.Text = FindingHelp.Text = NoFindings.Text = "";
        ShowAllFindings.Visibility = Visibility.Collapsed;
        SourceHighlight.Points = ResultHighlight.Points = null;
    }

    private void ShowFindings(Row row, FindingSet set)
    {
        FindingList.ItemsSource = set.Items;
        int count = set.Items.Length;
        FindingTitle.Text = set.Mode switch
        {
            "classes" => $"클래스 확률  {count:N0}개",
            "judged" => $"판정 통과  {count:N0}개",
            "raw" => $"기준 적용 전  {count:N0}개",
            "region" => $"마스크 영역  {count + set.Omitted:N0}개",
            "box" => $"검출  {count:N0}개",
            _ => "이미지 판정"
        };
        FindingSummary.Text = set.Mode switch
        {
            "classes" => "확률 높은 순",
            "image" => row.File,
            _ when set.Omitted > 0 => $"기록된 {count:N0}개 표시 · {set.Omitted:N0}개 생략",
            _ => string.Join("  ·  ", set.Items.GroupBy(f => f.Name).Select(g => $"{g.Key} {g.Count():N0}"))
        };
        bool spatial = set.Items.Any(f => f.Outline.Length != 0);
        FindingHelp.Text = spatial ? "클릭 위치 표시 · 두 번 클릭 확대" : "";
        NoFindings.Text = count > 0 ? "" : set.Mode == "image"
            ? row.Decision + (row.Score is double score ? $"\n점수 {score:F4}" : "") : "검출 없음";
        ShowAllFindings.Visibility = spatial ? Visibility.Visible : Visibility.Collapsed;
    }

    private void DrawFinding()
    {
        if (FindingList.SelectedItem is not Finding { Outline.Length: 4 } selected || !HasComparison)
        {
            SourceHighlight.Points = ResultHighlight.Points = null;
            return;
        }
        var outline = new PointCollection(selected.Outline.Select(point => new Point(
            Canvas.GetLeft(Result) + point.X * displayScale, Canvas.GetTop(Result) + point.Y * displayScale)));
        outline.Freeze();
        SourceHighlight.Points = ResultHighlight.Points = outline;
    }

    private void SelectFinding(object sender, SelectionChangedEventArgs e)
    {
        if (FindingList.SelectedItem is Finding { Outline.Length: 4 } item)
        {
            center = item.Center;
            DrawComparison();
        }
        else DrawFinding();
    }

    private void ZoomFinding(object sender, MouseButtonEventArgs e)
    {
        if (sender is not ListBoxItem { DataContext: Finding { Outline.Length: 4 } item }) return;
        center = item.Center;
        double width = item.Outline.Max(p => p.X) - item.Outline.Min(p => p.X);
        double height = item.Outline.Max(p => p.Y) - item.Outline.Min(p => p.Y);
        double scale = .7 * Math.Min(pane.Width / Math.Max(1, width), pane.Height / Math.Max(1, height));
        double fit = Math.Min(pane.Width / sourceWidth, pane.Height / sourceHeight);
        ZoomTo(Math.Max(fit, scale) * pixelsPerDip);
        e.Handled = true;
    }

    private void ResetFinding(object sender, RoutedEventArgs e)
    {
        FindingList.SelectedIndex = -1;
        Fit(sender, e);
    }
}
