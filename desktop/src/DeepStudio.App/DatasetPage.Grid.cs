using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private sealed record GridCandidate(GridCopy Copy, BoxLabel Outline)
    {
        public string Text => $"{Copy.Row}행 {Copy.Column}열";
    }

    private MaskEditing? gridPickMask;

    private void UpdateGridControls(bool ready)
    {
        if (FindName("MaskGridButton") is Button maskButton)
            maskButton.IsEnabled = ready && mask is not null;
        if (FindName("BoxGridButton") is Button boxButton)
            boxButton.IsEnabled = ready && boxEditing is not null && (uint)selectedBox < boxEditing.Rows.Length;
        if (gridPickMask is not null && (!ready || !ReferenceEquals(gridPickMask, mask)))
            EndGridPick();
    }

    private void OpenAnnotationGrid(object sender, RoutedEventArgs e)
    {
        if (loading || WorkspaceBusy() || stroking || IsDrawingBox || polygonPoints.Count != 0)
            return;
        if (gridPickMask is not null)
        {
            EndGridPick();
            Note.Text = "격자 기준 선택을 취소했습니다.";
            return;
        }
        if (boxEditing is { } boxes && (uint)selectedBox < boxes.Rows.Length)
        {
            var seed = boxes.Rows[selectedBox];
            var corners = seed.Corners;
            double width = (corners.Max(point => point.X) - corners.Min(point => point.X)) * imageWidth;
            double height = (corners.Max(point => point.Y) - corners.Min(point => point.Y)) * imageHeight;
            ShowGrid(width, height, (copy, _, _) => seed.GridCopy(copy.X, copy.Y, imageWidth, imageHeight) is { } label &&
                !boxes.Rows.Any(row => row.ClassId == label.ClassId && row.Coordinates.Length == label.Coordinates.Length &&
                    row.Coordinates.Zip(label.Coordinates).All(pair => Math.Abs(pair.First - pair.Second) < 1e-9)) ? label : null,
                copies =>
                {
                    if (!boxes.AddCopies(copies.Select(item => item.Outline)))
                        return 0;
                    RedrawBoxes();
                    return copies.Count;
                });
        }
        else if (mask is not null)
        {
            gridPickMask = mask;
            Canvas.PreviewMouseLeftButtonDown += PickGridMask;
            Canvas.PreviewKeyDown += CancelGridPick;
            Canvas.Focus();
            Note.Text = "격자로 복제할 결함 마스크를 원본에서 클릭하세요. Esc로 취소합니다.";
        }
    }

    private void CancelGridPick(object sender, KeyEventArgs e)
    {
        if (e.Key != Key.Escape)
            return;
        EndGridPick();
        Note.Text = "격자 기준 선택을 취소했습니다.";
        e.Handled = true;
    }

    private void EndGridPick()
    {
        gridPickMask = null;
        Canvas.PreviewMouseLeftButtonDown -= PickGridMask;
        Canvas.PreviewKeyDown -= CancelGridPick;
    }

    private void PickGridMask(object sender, MouseButtonEventArgs e)
    {
        var editor = gridPickMask;
        if (editor is null || !ReferenceEquals(editor, mask) || loading || WorkspaceBusy())
        {
            EndGridPick();
            return;
        }
        e.Handled = true;
        var point = e.GetPosition(Canvas);
        if (point.X < 0 || point.Y < 0 || editor.GridSeed((int)point.X, (int)point.Y) is not { } seed)
        {
            Note.Text = "배경이 아닌 결함 마스크를 클릭하세요.";
            return;
        }
        EndGridPick();
        var bounds = seed.Bounds;
        ShowGrid(bounds.Width, bounds.Height, (copy, pitchX, pitchY) =>
        {
            if ((copy.Column > 1 && pitchX < bounds.Width) || (copy.Row > 1 && pitchY < bounds.Height) ||
                !editor.CanCopyTo(seed, copy))
                return null;
            int x = bounds.X + copy.X;
            int y = bounds.Y + copy.Y;
            return BoxLabel.Rectangle(seed.ClassId, new((double)x / imageWidth, (double)y / imageHeight),
                new((double)(x + bounds.Width) / imageWidth, (double)(y + bounds.Height) / imageHeight));
        }, copies =>
        {
            int count = editor.AddGridCopies(seed, copies.Select(item => item.Copy));
            if (count > 0)
                RenderChanges();
            UpdateControls();
            return count;
        });
    }

    private void ShowGrid(double seedWidth, double seedHeight, Func<GridCopy, int, int, BoxLabel?> outline,
        Func<IReadOnlyList<GridCandidate>, int> apply)
    {
        var owner = Window.GetWindow(this);
        var panel = new DockPanel { Margin = new Thickness(14) };
        var form = new StackPanel();
        DockPanel.SetDock(form, Dock.Top);
        panel.Children.Add(form);
        var rows = Field("행 개수 (아래 방향)", 16);
        var cols = Field("열 개수 (오른쪽 방향)", 8);
        var dx = Field("가로 간격 (원본 px)", Math.Max(1, (int)Math.Ceiling(seedWidth * 1.15)));
        var dy = Field("세로 간격 (원본 px)", Math.Max(1, (int)Math.Ceiling(seedHeight * 1.15)));
        var preview = new Button { Content = "후보 미리보기", Margin = new Thickness(0, 8, 0, 4) };
        form.Children.Add(preview);
        var summary = new TextBlock { TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 0, 6) };
        form.Children.Add(summary);
        var commands = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right };
        DockPanel.SetDock(commands, Dock.Bottom);
        panel.Children.Add(commands);
        var confirm = new Button { Content = "선택 후보 적용", IsDefault = true, Margin = new Thickness(6, 8, 0, 0) };
        commands.Children.Add(new Button { Content = "취소", IsCancel = true, Margin = new Thickness(6, 8, 0, 0) });
        commands.Children.Add(confirm);
        var list = new ListBox { DisplayMemberPath = nameof(GridCandidate.Text), SelectionMode = SelectionMode.Extended };
        panel.Children.Add(list);
        var dialog = new Window { Owner = owner, Title = "격자 복제", Width = 410, Height = 580, Content = panel,
            WindowStartupLocation = WindowStartupLocation.CenterOwner };
        var existing = boxEditing?.Rows ?? [];
        bool current = false;
        double opacity = BoxOverlay.Opacity;
        BoxOverlay.Opacity = 1;
        list.SelectionChanged += (_, _) => DrawCandidates();
        preview.Click += (_, _) => Refresh();
        confirm.Click += (_, _) => { if (current && list.SelectedItems.Count > 0) dialog.DialogResult = true; };
        foreach (var field in new[] { rows, cols, dx, dy })
            field.TextChanged += (_, _) => { current = false; confirm.IsEnabled = false; };
        try
        {
            Refresh();
            if (dialog.ShowDialog() == true)
            {
                int added = apply(list.SelectedItems.Cast<GridCandidate>().OrderBy(item => item.Copy.Row)
                    .ThenBy(item => item.Copy.Column).ToArray());
                Note.Text = $"격자 복제 {added}개를 추가했습니다. 되돌리기 한 번으로 취소할 수 있습니다.";
            }
        }
        finally
        {
            BoxOverlay.Opacity = opacity;
            ShowBoxes();
        }

        TextBox Field(string name, int value)
        {
            var input = new TextBox { Text = value.ToString(System.Globalization.CultureInfo.InvariantCulture), MaxLength = 10 };
            var label = new System.Windows.Controls.Label { Content = name, Target = input };
            form.Children.Add(label);
            form.Children.Add(input);
            return input;
        }

        void DrawCandidates()
        {
            confirm.IsEnabled = current && list.SelectedItems.Count > 0;
            BoxOverlay.Show([.. existing, .. list.SelectedItems.Cast<GridCandidate>().Select(item => item.Outline)],
                selectedBox, null, -1, [], boxColors);
        }

        void Refresh()
        {
            current = false;
            list.ItemsSource = null;
            try
            {
                if (!int.TryParse(rows.Text, out int r) || !int.TryParse(cols.Text, out int c) ||
                    !int.TryParse(dx.Text, out int x) || !int.TryParse(dy.Text, out int y))
                    throw new ArgumentException("행·열 개수와 원본 간격을 정수로 입력하세요.");
                var candidates = new List<GridCandidate>();
                foreach (var copy in AnnotationGrid.Copies(r, c, x, y))
                    if (outline(copy, x, y) is { } box)
                        candidates.Add(new(copy, box));
                current = true;
                list.ItemsSource = candidates;
                list.SelectAll();
                summary.Text = $"복제 후보 {candidates.Count}개 · 범위 밖 또는 겹침 제외 {r * c - 1 - candidates.Count}개\n" +
                    "Ctrl+클릭으로 후보를 제외할 수 있습니다. 기준 정답은 그대로 둡니다.";
            }
            catch (ArgumentException error) { summary.Text = error.Message; }
            DrawCandidates();
        }
    }
}
