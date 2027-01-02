using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;

namespace DeepStudio.App;

public partial class AlignmentPage
{
    private sealed record PointRow(string Id, string Label, string Prediction, string Score, string Residual);
    private BitmapSource? frame;
    private double zoom = 1;
    private int relocate = -1;
    private double[][] predicted = [];
    private double[] residuals = [];
    private bool[] inliers = [];

    private void DisplayFile()
    {
        frame = null;
        Picture.Source = null;
        relocate = -1;
        zoom = 1;
        ClearInference();
        if (Current is Entry entry)
        {
            try
            {
                using var stream = File.OpenRead(SourceFile(entry));
                frame = BitmapFrame.Create(stream, BitmapCreateOptions.IgnoreColorProfile, BitmapCacheOption.OnLoad);
                frame.Freeze();
                Picture.Source = frame;
            }
            catch (Exception ex) { Error(ex); }
        }
        Empty.Visibility = frame == null ? Visibility.Visible : Visibility.Collapsed;
        Resize();
    }

    private void Resize()
    {
        double scale = frame == null ? 0 : Math.Max(.001, Math.Min(
            (Viewer.ActualWidth - 4) / frame.PixelWidth, (Viewer.ActualHeight - 4) / frame.PixelHeight)) * zoom;
        Surface.Width = (frame?.PixelWidth ?? 0) * scale;
        Surface.Height = (frame?.PixelHeight ?? 0) * scale;
        ZoomLabel.Text = frame == null ? "" : $"{frame.PixelWidth}×{frame.PixelHeight}  {scale:P0}";
        Draw();
    }

    private void ViewportChanged(object sender, SizeChangedEventArgs args) => Resize();
    private void Fit(object sender, RoutedEventArgs args) { zoom = 1; Resize(); }

    private void Wheel(object sender, MouseWheelEventArgs args)
    {
        if (frame == null) return;
        args.Handled = true;
        var relative = args.GetPosition(Surface);
        var screen = args.GetPosition(Viewer);
        double factor = Math.Clamp(zoom * (args.Delta > 0 ? 1.25 : .8), 1, 24) / zoom;
        zoom *= factor;
        Resize();
        Viewer.UpdateLayout();
        Viewer.ScrollToHorizontalOffset(relative.X * factor - screen.X);
        Viewer.ScrollToVerticalOffset(relative.Y * factor - screen.Y);
    }

    private void Mark(object sender, MouseButtonEventArgs args)
    {
        if (Current == null || frame == null || Files.SelectedItems.Count != 1) return;
        var mouse = args.GetPosition(Surface);
        var point = new[] { mouse.X / Surface.Width * frame.PixelWidth, mouse.Y / Surface.Height * frame.PixelHeight };
        Place(point);
    }

    private void Place(double[] point)
    {
        if (Current is not Entry entry) return;
        if (relocate >= 0 && relocate < entry.Points.Count) entry.Points[relocate] = point;
        else if (entry.Points.Count < data.Count) entry.Points.Add(point);
        else { Status.Text = "좌표 표에서 수정할 번호를 선택한 뒤 새 위치를 클릭하세요."; return; }
        relocate = -1;
        SaveEdit($"{entry.Name} · {entry.Points.Count}/{data.Count}점 저장");
        Draw();
    }

    private void PointSelected(object sender, SelectionChangedEventArgs args)
    {
        if (Coordinates.SelectedIndex < 0 || Current == null) return;
        relocate = Math.Min(Coordinates.SelectedIndex, Current.Points.Count);
        Instruction.Text = $"P{relocate + 1} 새 위치를 클릭하세요. Esc로 취소";
    }

    private void Undo(object sender, RoutedEventArgs args)
    {
        if (Current is not Entry entry || entry.Points.Count == 0) return;
        entry.Points.RemoveAt(entry.Points.Count - 1);
        AfterRemoval(entry);
    }

    private void ResetPoints(object sender, RoutedEventArgs args)
    {
        if (Current is not Entry entry || entry.Points.Count == 0 ||
            MessageBox.Show(Window.GetWindow(this), $"{entry.Name}의 모든 기준점을 지울까요?",
                "기준점 초기화", MessageBoxButton.YesNo) != MessageBoxResult.Yes) return;
        entry.Points.Clear();
        AfterRemoval(entry);
    }

    private void AfterRemoval(Entry entry)
    {
        if (data.Reference == entry.File) data.Reference = "";
        relocate = -1;
        SaveEdit("수정한 기준점을 저장했습니다.");
        Draw();
    }

    private void Shortcut(object sender, KeyEventArgs args)
    {
        if (!Editor.IsEnabled || Keyboard.FocusedElement is TextBox) return;
        if (args.Key == Key.Z && Keyboard.Modifiers == ModifierKeys.Control) Undo(this, new RoutedEventArgs());
        else if (args.Key == Key.Escape) { relocate = -1; Draw(); }
        else return;
        args.Handled = true;
    }

    private void Draw()
    {
        Overlay.Children.Clear();
        var points = Current?.Points ?? [];
        if (frame != null)
        {
            for (int i = 0; i < points.Count; i++) Marker(points[i], i, Brushes.Turquoise, true);
            for (int i = 0; i < predicted.Length; i++)
                Marker(predicted[i], i, inliers.Length > i && !inliers[i] ? Brushes.HotPink : Brushes.Orange, false);
        }
        string Format(double[] p) => $"{p[0]:F1}, {p[1]:F1}";
        Coordinates.ItemsSource = Enumerable.Range(0, Math.Max(data.Count, predicted.Length)).Select(i =>
            new PointRow($"P{i+1}", i < points.Count ? Format(points[i]) : "—",
                i < predicted.Length ? Format(predicted[i]) : "—",
                i < predicted.Length ? $"{predicted[i][2]:P1}" : "—",
                i < residuals.Length ? (inliers[i] ? $"{residuals[i]:F2}" : "제외") : "—")).ToArray();
        Instruction.Text = relocate >= 0 ? $"P{relocate+1} 새 위치 · Esc 취소" :
            points.Count < data.Count ? $"P{points.Count+1} 위치 클릭 · 휠 확대" : "번호 선택 후 클릭으로 수정";
    }

    private void Marker(double[] p, int index, Brush color, bool truth)
    {
        double x = p[0] / frame!.PixelWidth * Surface.Width, y = p[1] / frame.PixelHeight * Surface.Height;
        double radius = truth ? 6 : 10;
        var dot = new Ellipse { Width = radius * 2, Height = radius * 2, Stroke = color, StrokeThickness = 2.5 };
        Canvas.SetLeft(dot, x - radius);
        Canvas.SetTop(dot, y - radius);
        Overlay.Children.Add(dot);
        var badge = new TextBlock { Text = $" P{index+1} ", Background = Brushes.Black, Foreground = color,
                                    FontSize = 12, FontWeight = FontWeights.SemiBold };
        Canvas.SetLeft(badge, Math.Clamp(x + 7, 0, Math.Max(0, Surface.Width - 34)));
        Canvas.SetTop(badge, Math.Clamp(y + (truth ? -24 : 9), 0, Math.Max(0, Surface.Height - 18)));
        Overlay.Children.Add(badge);
    }

    private void InvalidatePrediction(object sender, TextChangedEventArgs args)
    {
        if (IsInitialized && !updating) ClearInference();
    }

    private void ClearInference()
    {
        Decision.Text = "검사 대기";
        Pose.Text = "ΔX  —     ΔY  —     θ  —";
        predicted = [];
        residuals = [];
        inliers = [];
        Draw();
    }

    private void ShowResult(JsonElement result)
    {
        predicted = result.GetProperty("points").Deserialize<double[][]>()!;
        var pose = result.GetProperty("pose");
        if (pose.ValueKind == JsonValueKind.Object)
        {
            double Number(string key) => pose.GetProperty(key).GetDouble();
            residuals = pose.GetProperty("residuals").Deserialize<double[]>()!;
            inliers = pose.GetProperty("inliers").Deserialize<bool[]>()!;
            Decision.Text = $"정렬 가능 · {inliers.Count(v => v)}/{predicted.Length}점 · RMS {Number("rmse"):F2} px";
            Pose.Text = $"ΔX {Number("dx"):F2} px   ΔY {Number("dy"):F2} px\nθ {Number("angle"):F3}°   대상 {result.GetProperty("score").GetDouble():P1}";
        }
        else
        {
            Decision.Text = "보류 · " + result.GetProperty("reason").GetString();
            Pose.Text = $"대상 {result.GetProperty("score").GetDouble():P1} · 보정값 미적용";
        }
        Draw();
    }
}
