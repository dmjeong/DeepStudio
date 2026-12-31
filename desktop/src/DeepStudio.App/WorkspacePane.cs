using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;

namespace DeepStudio.App;

/// <summary>One fixed-width side of a star-sized canvas. Hiding it keeps the loaded view alive.</summary>
internal sealed class WorkspacePane
{
    private sealed record Preference(double Width, bool Visible);
    private readonly ToggleButton toggle;
    private readonly FrameworkElement panel;
    private readonly GridSplitter grip;
    private readonly ColumnDefinition column, gap;
    private readonly GridLength gapWidth;
    private readonly double initial, minimum, maximum;
    private readonly string? file;
    private double preferred;
    private bool temporaryHide;

    internal WorkspacePane(string key, ToggleButton toggle, FrameworkElement panel, GridSplitter grip,
        double minimum, double maximum, bool persist)
    {
        this.toggle = toggle;
        this.panel = panel;
        this.grip = grip;
        this.minimum = minimum;
        this.maximum = maximum;
        var grid = (Grid)panel.Parent;
        column = grid.ColumnDefinitions[Grid.GetColumn(panel)];
        gap = grid.ColumnDefinitions[Grid.GetColumn(grip)];
        gapWidth = gap.Width;
        initial = column.Width.Value;
        if (persist)
            file = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "DeepVisionStudio", "layout", key + ".json");

        var saved = Read();
        preferred = saved.Width;
        toggle.IsChecked = saved.Visible;
        toggle.Checked += VisibilityChanged;
        toggle.Unchecked += VisibilityChanged;
        grip.DragCompleted += (_, e) => { if (e.Canceled) Apply(); else CommitWidth(); };
        grip.KeyUp += (_, e) => { if (e.Key is Key.Left or Key.Right) CommitWidth(); };
        grip.MouseDoubleClick += (_, e) =>
        {
            if (e.ChangedButton != MouseButton.Left) return;
            e.Handled = true;
            preferred = initial;
            Apply();
            Save();
        };
        grid.SizeChanged += (_, e) =>
        {
            if (e.WidthChanged && !grip.IsDragging) Apply();
        };
        Apply();
    }

    private Preference Read()
    {
        if (file is not null && File.Exists(file))
        {
            try
            {
                var saved = JsonSerializer.Deserialize<Preference>(File.ReadAllText(file));
                if (saved is not null && double.IsFinite(saved.Width) && saved.Width >= minimum && saved.Width <= maximum)
                    return saved;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
            { System.Diagnostics.Trace.WriteLine(ex.Message); }
        }
        return new(initial, true);
    }

    private void Save()
    {
        if (file is null) return;
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(file)!);
            File.WriteAllText(file, JsonSerializer.Serialize(new Preference(preferred, toggle.IsChecked == true)));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        { System.Diagnostics.Trace.WriteLine(ex.Message); }
    }

    private void VisibilityChanged(object sender, RoutedEventArgs e)
    {
        Apply();
        Save();
    }

    private void CommitWidth()
    {
        if (temporaryHide || toggle.IsChecked != true) return;
        preferred = Math.Clamp(column.Width.Value, minimum, maximum);
        Save();
    }

    internal void HideTemporarily(bool value)
    {
        if (temporaryHide == value) return;
        temporaryHide = value;
        toggle.IsEnabled = !value;
        Apply();
    }

    private void Apply()
    {
        bool show = !temporaryHide && toggle.IsChecked == true;
        // Limit both side panes on small workstations without losing the preferred wide-screen size.
        double host = ((Grid)panel.Parent).ActualWidth;
        double limit = host > 0 ? Math.Clamp(host * .26, minimum, maximum) : maximum;
        panel.Visibility = grip.Visibility = show ? Visibility.Visible : Visibility.Collapsed;
        column.MinWidth = show ? minimum : 0;
        column.MaxWidth = show ? limit : 0;
        column.Width = new GridLength(show ? Math.Min(preferred, limit) : 0);
        gap.Width = show ? gapWidth : new GridLength(0);
    }
}
