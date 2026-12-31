using System.Windows;
using System.Windows.Controls;

namespace DeepStudio.App;

public partial class ReviewPage
{
    // These are stable raw record indices, not positions on the currently sorted page.
    private readonly HashSet<int> marked = [];

    private void ResetMarks()
    {
        marked.Clear();
        SelectedOnly.IsChecked = false;
        MarkCount.Text = "선택 0장";
        UpdateInputActions();
    }

    private async void ToggleMark(object sender, RoutedEventArgs e)
    {
        if (populating || sender is not CheckBox { DataContext: Row row } checkbox) return;
        SetMark(row, checkbox.IsChecked == true);
        if (SelectedOnly.IsChecked == true)
            await LoadPageAsync(count == offset + 1 ? Math.Max(0, offset - PerPage) : offset);
    }

    private void SetMark(Row row, bool value)
    {
        row.Marked = value;
        if (value) marked.Add(row.Index);
        else marked.Remove(row.Index);
        MarkCount.Text = $"선택 {marked.Count:N0}장";
        UpdateInputActions();
    }

    private async void SelectMatching(object sender, RoutedEventArgs e) => await SelectMatchingAsync();

    private async Task SelectMatchingAsync()
    {
        if (workspace is null || runId.Length == 0) return;
        var revision = pageRevision;
        MarkAll.IsEnabled = false;
        try
        {
            var matches = await workspace.RequestAsync("inference_results", PageRequest(0, true));
            if (revision != pageRevision) return;
            foreach (var value in matches.GetProperty("indices").EnumerateArray())
                marked.Add(value.GetInt32());
            MarkCount.Text = $"선택 {marked.Count:N0}장";
            UpdateInputActions();
            foreach (Row row in Rows.Items) row.Marked = marked.Contains(row.Index);
        }
        catch (Exception error) { if (revision == pageRevision) Note.Text = error.Message; }
        finally { MarkAll.IsEnabled = true; }
    }

    private async void ClearMarks(object sender, RoutedEventArgs e)
    {
        ResetMarks();
        await LoadPageAsync(0);
    }

    private async void FilterMarks(object sender, RoutedEventArgs e) => await LoadPageAsync(0);

    private object PageRequest(int pageOffset, bool indicesOnly = false, bool includeInputs = false) => new
    {
        include_inputs = includeInputs, project_path = attachedProject, run_id = runId, saved = archived, offset = pageOffset, limit = PerPage,
        search = Search.Text, class_name = Classes.SelectedIndex > 0 ? Classes.SelectedItem : "",
        decision = Decisions.SelectedIndex > 0 ? Decisions.SelectedItem : "", threshold = anomalyThreshold,
        sort = Order.SelectedValue, descending = Descending.IsChecked == true, segment_rules = overrides,
        thumbnails = !indicesOnly && GridMode.IsChecked == true, matching_indices_only = indicesOnly,
        selected_only = SelectedOnly.IsChecked == true,
        selected = SelectedOnly.IsChecked == true ? marked.ToArray() : Array.Empty<int>(),
    };
}
