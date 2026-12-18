using System.Collections.Immutable;
using System.Globalization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;

namespace DeepStudio.App;

internal sealed record AnchoredGridCandidate(AnchoredGridCell Cell, BoxLabel Outline, MaskGridPlacement? Mask = null)
{
    public string Caption => Cell.IsSeed ? "1행 1열 · 기준 교체" : $"{Cell.Row}행 {Cell.Column}열";
}

public partial class AnchoredGridWindow : Window
{
    private static readonly IReadOnlyDictionary<int, Brush> OutlineColors = new Dictionary<int, Brush>
    {
        [-1] = Brushes.White
    };
    private readonly GridPoint seed;
    private readonly BoxLabel seedOutline;
    private readonly int imageWidth;
    private readonly int imageHeight;
    private readonly Func<AnchoredGridCell, bool, AnchoredGridCandidate?> describe;
    private int anchorPicking = -1;
    private bool initialized;
    private bool previewCurrent;

    internal AnchoredGridWindow(ImageSource photo, ImageSource? mask, int width, int height, GridPoint origin,
        double seedWidth, double seedHeight, BoxLabel seedOutline, bool canReplace,
        Func<AnchoredGridCell, bool, AnchoredGridCandidate?> describe)
    {
        InitializeComponent();
        this.seedOutline = seedOutline;
        seed = origin;
        imageWidth = width;
        imageHeight = height;
        this.describe = describe;
        Photo.Source = photo;
        MaskPreview.Source = mask;
        Surface.Width = width;
        Surface.Height = height;
        Preview.DrawingScale = Math.Min(1, 500.0 / Math.Max(width, height));
        SeedLabel.Text = $"첫 칸 중심 X {origin.X:0.###}, Y {origin.Y:0.###} px · 기준점을 직접 입력하거나 원본에서 찍으세요.";
        ColumnX.Text = FarX.Text = Number(origin.X + 7 * seedWidth * 1.15);
        RowY.Text = FarY.Text = Number(origin.Y + 15 * seedHeight * 1.15);
        RowX.Text = Number(origin.X);
        ColumnY.Text = Number(origin.Y);
        ReplaceSeed.IsEnabled = canReplace;
        ReplaceSeed.IsChecked = canReplace;
        initialized = true;
        PerspectiveChanged(this, new RoutedEventArgs());
    }

    internal IReadOnlyList<AnchoredGridCandidate> Selected { get; private set; } = [];
    internal bool ReplaceSelectedSeed => ReplaceSeed.IsChecked == true && Selected.Any(item => item.Cell.IsSeed);

    private static string Number(double number) => number.ToString("0.###", CultureInfo.InvariantCulture);

    private void ChangeInputs(object sender, TextChangedEventArgs e)
    {
        if (!initialized)
            return;
        previewCurrent = false;
        CandidatesList.ItemsSource = null;
        ApplyButton.IsEnabled = false;
        Summary.Text = "기준점이 바뀌었습니다. 후보를 다시 미리 보세요.";
        Draw();
    }

    private void ChangeReplace(object sender, RoutedEventArgs e)
    {
        if (initialized)
            Refresh();
    }

    private void PerspectiveChanged(object sender, RoutedEventArgs e)
    {
        if (!initialized)
            return;
        FarX.IsEnabled = FarY.IsEnabled = FarPick.IsEnabled = Perspective.IsChecked == true;
        if (FarPick.IsEnabled == false && anchorPicking == 2)
            anchorPicking = -1;
        Refresh();
    }

    private void PickAnchor(object sender, RoutedEventArgs e)
    {
        anchorPicking = int.Parse((string)((Button)sender).Tag, CultureInfo.InvariantCulture);
        Summary.Text = $"{new[] { "가로", "세로", "대각" }[anchorPicking]} 마지막 칩 중심을 원본에서 클릭하세요.";
    }

    private void ImageClick(object sender, MouseButtonEventArgs e)
    {
        if (anchorPicking < 0)
            return;
        Point point = e.GetPosition(Surface);
        var (x, y) = anchorPicking switch
        {
            0 => (ColumnX, ColumnY),
            1 => (RowX, RowY),
            _ => (FarX, FarY)
        };
        x.Text = Number(Math.Clamp(point.X, 0, imageWidth));
        y.Text = Number(Math.Clamp(point.Y, 0, imageHeight));
        anchorPicking = -1;
        e.Handled = true;
        Refresh();
    }

    private void PreviewGrid(object sender, RoutedEventArgs e) => Refresh();

    private void ChangeCandidates(object sender, SelectionChangedEventArgs e)
    {
        if (initialized)
            Draw();
    }

    private void ApplyGrid(object sender, RoutedEventArgs e)
    {
        if (!previewCurrent || CandidatesList.SelectedItems.Count == 0)
            return;
        Selected = CandidatesList.SelectedItems.Cast<AnchoredGridCandidate>()
            .OrderBy(item => item.Cell.Row).ThenBy(item => item.Cell.Column).ToArray();
        DialogResult = true;
    }

    private void Refresh()
    {
        previewCurrent = false;
        CandidatesList.ItemsSource = null;
        try
        {
            if (!int.TryParse(RowsInput.Text, out int rows) || !int.TryParse(ColumnsInput.Text, out int columns))
                throw new ArgumentException("행·열 수를 정수로 입력하세요.");
            if (ReadPoint(ColumnX, ColumnY) is not { } column || ReadPoint(RowX, RowY) is not { } row)
                throw new ArgumentException("가로·세로 끝점은 유한한 숫자여야 합니다.");
            GridPoint? far = Perspective.IsChecked != true ? null : ReadPoint(FarX, FarY) ??
                throw new ArgumentException("대각 끝점은 유한한 숫자여야 합니다.");
            var cells = AnchoredGrid.Create(rows, columns, seed, column, row, far);
            bool replace = ReplaceSeed.IsChecked == true;
            var choices = cells.Where(cell => replace || !cell.IsSeed)
                .Select(cell => describe(cell, replace)).OfType<AnchoredGridCandidate>().ToArray();
            previewCurrent = true;
            CandidatesList.ItemsSource = choices;
            CandidatesList.SelectAll();
            Summary.Text = $"후보 {choices.Length}개 · 제외 {cells.Count - choices.Length - (replace ? 0 : 1)}개\n" +
                "Ctrl+클릭으로 후보를 제외할 수 있습니다.";
        }
        catch (ArgumentException error) { Summary.Text = error.Message; }
        Draw();
    }

    private void Draw()
    {
        ApplyButton.IsEnabled = previewCurrent && CandidatesList.SelectedItems.Count > 0;
        var selected = CandidatesList.SelectedItems.Cast<AnchoredGridCandidate>().ToArray();
        ImmutableArray<BoxLabel> labels = [.. selected.Select(candidate => candidate.Outline)];
        if (!selected.Any(candidate => candidate.Cell.IsSeed))
            labels = labels.Insert(0, new(-1, seedOutline.Coordinates));
        Preview.Show(labels, -1, null, -1, [], OutlineColors);

        AnchorMarks.Children.Clear();
        Mark(seed, Brushes.White);
        if (ReadPoint(ColumnX, ColumnY) is { } column)
            Mark(column, Brushes.Cyan);
        if (ReadPoint(RowX, RowY) is { } row)
            Mark(row, Brushes.Gold);
        if (Perspective.IsChecked == true && ReadPoint(FarX, FarY) is { } far)
            Mark(far, Brushes.Magenta);
    }

    private void Mark(GridPoint point, Brush color)
    {
        if (point.X < 0 || point.X > imageWidth || point.Y < 0 || point.Y > imageHeight)
            return;
        double diameter = Math.Max(4, Math.Max(imageWidth, imageHeight) / 110.0);
        var marker = new Ellipse { Width = diameter, Height = diameter, Stroke = Brushes.Black,
            StrokeThickness = Math.Max(1, diameter / 7), Fill = color };
        Canvas.SetLeft(marker, point.X - diameter / 2);
        Canvas.SetTop(marker, point.Y - diameter / 2);
        AnchorMarks.Children.Add(marker);
    }

    private static GridPoint? ReadPoint(TextBox x, TextBox y) =>
        double.TryParse(x.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double a) &&
        double.TryParse(y.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out double b) &&
        double.IsFinite(a) && double.IsFinite(b)
            ? new(a, b) : null;
}
