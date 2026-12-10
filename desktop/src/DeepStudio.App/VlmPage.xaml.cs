using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class VlmPage : UserControl
{
    private sealed record VlmModel(string Id, string Name, string Architecture, string Repository, int DefaultBudget,
        int[] Budgets, string Adapter);
    private sealed record BudgetOption(int Value, string Name);
    private sealed record ComparisonRow(string Name, string Accuracy, string Missed, string FalseReject,
        string Abstain, string P50, string P95, string Status);

    private Workspace? workspace;
    private string? knownProject;
    private bool loading;
    private bool running;
    private string currentPath = "";
    private string resultFolder = "";
    private int imageWidth;
    private int imageHeight;
    private int previewRequest;
    private Point? roiStart;
    private Point? roiEnd;

    public VlmPage()
    {
        InitializeComponent();
    }

    internal void Attach(Workspace context) => workspace = context;

    internal async Task ActivateAsync()
    {
        if (workspace?.Connected != true || loading || running || knownProject == workspace.ProjectPath)
            return;
        string location = workspace.ProjectPath;
        loading = true;
        try
        {
            var result = await workspace.RequestAsync("vlm_settings", new { project_path = location });
            if (location != workspace.ProjectPath)
                return;
            DataPath.Text = Field(result, "data");
            OutputPath.Text = Field(result, "output");
            Classes.Text = string.Join(", ", result.GetProperty("classes").EnumerateArray().Select(item => item.GetString()));
            Binary.Text = Field(result, "llama_server");
            ImagePath.Clear();
            BasePath.Clear();
            ReferencePath.Clear();
            Roi.Clear();
            currentPath = "";
            Preview.Source = null;
            var models = result.GetProperty("models").EnumerateArray().Select(item => new VlmModel(
                Field(item, "id"), Field(item, "title"), Field(item, "architecture"), Field(item, "repository"),
                item.GetProperty("default_budget").GetInt32(), item.GetProperty("budgets").EnumerateArray()
                    .Select(value => value.GetInt32()).ToArray(), Field(item, "adapter"))).ToArray();
            Model.ItemsSource = models;
            Model.SelectedItem = models.FirstOrDefault(item => item.Id == Field(result, "default_model"));
            Message.Text = result.GetProperty("runtime_present").GetBoolean()
                ? "VLM 실행 파일을 찾았습니다."
                : "학습과 검사는 Windows NVIDIA 환경을 준비한 뒤 실행할 수 있습니다.";
            knownProject = location;
        }
        catch (Exception error)
        {
            Message.Text = error.Message;
        }
        finally
        {
            loading = false;
        }
    }

    private void ChangeModel(object sender, SelectionChangedEventArgs e)
    {
        if (Model.SelectedItem is not VlmModel model)
            return;
        Budget.ItemsSource = model.Budgets.Select(value => new BudgetOption(value,
            model.Architecture == "gemma4" ? $"{value} 토큰" : $"긴 변 {value} px")).ToArray();
        Budget.SelectedItem = ((BudgetOption[])Budget.ItemsSource).FirstOrDefault(item => item.Value == model.DefaultBudget);
        AdapterPath.Text = model.Adapter;
        BasePath.Clear();
        BasePath.ToolTip = model.Repository;
    }

    private void BrowseFolder(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: string name } || FindName(name) is not TextBox input)
            return;
        var dialog = new OpenFolderDialog();
        if (Directory.Exists(input.Text))
            dialog.InitialDirectory = input.Text;
        if (dialog.ShowDialog(Window.GetWindow(this)) == true)
            input.Text = dialog.FolderName;
    }

    private async void BrowseFile(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: string name } || FindName(name) is not TextBox input)
            return;
        var dialog = new OpenFileDialog
        {
            Filter = name is "SetupPython" or "Binary"
                ? "실행 파일 (*.exe)|*.exe"
                : "이미지 (*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff;*.webp)|*.png;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff;*.webp",
        };
        if (dialog.ShowDialog(Window.GetWindow(this)) == true)
        {
            input.Text = dialog.FileName;
            if (name == "ImagePath")
                await LoadPreviewAsync();
        }
    }

    private async void ImagePathChanged(object sender, RoutedEventArgs e) => await LoadPreviewAsync();

    private async Task LoadPreviewAsync()
    {
        if (workspace?.Connected != true || running)
            return;
        string path = ImagePath.Text.Trim();
        if (path == currentPath || path.Length == 0)
            return;
        int request = ++previewRequest;
        try
        {
            var reply = await workspace.RequestAsync("vlm_preview", new { image = path });
            if (request != previewRequest)
                return;
            using var bytes = new MemoryStream(Convert.FromBase64String(Field(reply, "preview_base64")));
            var bitmap = new BitmapImage();
            bitmap.BeginInit();
            bitmap.CacheOption = BitmapCacheOption.OnLoad;
            bitmap.StreamSource = bytes;
            bitmap.EndInit();
            bitmap.Freeze();
            Preview.Source = bitmap;
            imageWidth = reply.GetProperty("width").GetInt32();
            imageHeight = reply.GetProperty("height").GetInt32();
            currentPath = path;
            Roi.Clear();
            DrawRoi();
        }
        catch (Exception error)
        {
            if (request != previewRequest)
                return;
            currentPath = "";
            Preview.Source = null;
            imageWidth = imageHeight = 0;
            Roi.Clear();
            DrawRoi();
            Message.Text = error.Message;
        }
    }

    private Rect DisplayBounds()
    {
        if (imageWidth <= 0 || imageHeight <= 0 || ImageFrame.ActualWidth <= 0 || ImageFrame.ActualHeight <= 0)
            return Rect.Empty;
        double scale = Math.Min(ImageFrame.ActualWidth / imageWidth, ImageFrame.ActualHeight / imageHeight);
        double width = imageWidth * scale, height = imageHeight * scale;
        return new((ImageFrame.ActualWidth - width) / 2, (ImageFrame.ActualHeight - height) / 2, width, height);
    }

    private Point Unscale(Point point, Rect box) => new(
        Math.Clamp((point.X - box.X) * imageWidth / box.Width, 0, imageWidth),
        Math.Clamp((point.Y - box.Y) * imageHeight / box.Height, 0, imageHeight));

    private void StartRoi(object sender, MouseButtonEventArgs e)
    {
        var bounds = DisplayBounds();
        var point = e.GetPosition(RoiCanvas);
        if (running || bounds.IsEmpty || !bounds.Contains(point) || !RoiCanvas.CaptureMouse())
            return;
        roiStart = roiEnd = Unscale(point, bounds);
        e.Handled = true;
    }

    private void MoveRoi(object sender, MouseEventArgs e)
    {
        if (roiStart is null || !RoiCanvas.IsMouseCaptured)
            return;
        var bounds = DisplayBounds();
        if (!bounds.IsEmpty)
            roiEnd = Unscale(e.GetPosition(RoiCanvas), bounds);
        DrawRoi();
    }

    private void FinishRoi(object sender, MouseButtonEventArgs e)
    {
        if (roiStart is Point first && roiEnd is Point end && RoiCanvas.IsMouseCaptured)
        {
            roiStart = roiEnd = null;
            RoiCanvas.ReleaseMouseCapture();
            int l = (int)Math.Floor(Math.Min(first.X, end.X)), t = (int)Math.Floor(Math.Min(first.Y, end.Y));
            int r = (int)Math.Ceiling(Math.Max(first.X, end.X)), b = (int)Math.Ceiling(Math.Max(first.Y, end.Y));
            if (l < r && t < b && Math.Abs(first.X - end.X) >= 1 && Math.Abs(first.Y - end.Y) >= 1)
                Roi.Text = $"{l},{t},{r},{b}";
            DrawRoi();
            e.Handled = true;
        }
    }

    private void LoseRoi(object sender, MouseEventArgs e)
    {
        roiStart = roiEnd = null;
        DrawRoi();
    }

    private void ImageFrameResized(object sender, SizeChangedEventArgs e) => DrawRoi();
    private void RoiChanged(object sender, TextChangedEventArgs e) => DrawRoi();
    private void ClearRoi(object sender, RoutedEventArgs e) => Roi.Clear();

    private void DrawRoi()
    {
        if (Box is null)
            return;
        Rect bounds = DisplayBounds();
        Rect area = Rect.Empty;
        if (roiStart is Point start && roiEnd is Point end)
            area = new(start, end);
        else if (TryRoi(out var coords) && coords is { Length: 4 })
            area = new(new Point(coords[0], coords[1]), new Point(coords[2], coords[3]));
        if (bounds.IsEmpty || area.IsEmpty || area.Width <= 0 || area.Height <= 0)
        {
            Box.Visibility = Visibility.Collapsed;
            return;
        }
        Box.Visibility = Visibility.Visible;
        Canvas.SetLeft(Box, bounds.X + area.X * bounds.Width / imageWidth);
        Canvas.SetTop(Box, bounds.Y + area.Y * bounds.Height / imageHeight);
        Box.Width = area.Width * bounds.Width / imageWidth;
        Box.Height = area.Height * bounds.Height / imageHeight;
    }

    private bool TryRoi(out int[]? coords)
    {
        coords = null;
        if (string.IsNullOrWhiteSpace(Roi?.Text))
            return true;
        var parts = Roi.Text.Split([',', ' ', '\t'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (parts.Length != 4)
            return false;
        var values = new int[4];
        for (int i = 0; i < 4; i++)
            if (!int.TryParse(parts[i], NumberStyles.None, CultureInfo.InvariantCulture, out values[i]))
                return false;
        if (values[0] >= values[2] || values[1] >= values[3])
            return false;
        coords = values;
        return true;
    }

    private int[]? Coordinates() => TryRoi(out var coords) ? coords
        : throw new InvalidOperationException("검사 영역을 x1,y1,x2,y2 원본 픽셀 좌표로 입력하세요.");

    private async void SaveSample(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || loading || running)
            return;
        try
        {
            var reply = await workspace.RequestAsync("vlm_save_sample", new
            {
                data = DataPath.Text.Trim(), image = ImagePath.Text.Trim(), label = Label.Text.Trim(),
                split = (Split.SelectedItem as ComboBoxItem)?.Content?.ToString(), roi = Coordinates(),
            });
            AddLog("데이터 저장 · " + Field(reply, "path"));
        }
        catch (Exception error)
        {
            Message.Text = error.Message;
        }
    }

    private async void Run(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || running || loading || sender is not Button { Tag: string action })
            return;
        try
        {
            if (action is not ("setup" or "compare") && Model.SelectedItem is not VlmModel)
                throw new InvalidOperationException("VLM 모델을 선택하세요.");
            var model = Model.SelectedItem as VlmModel;
            if (!int.TryParse(Epochs.Text, NumberStyles.None, CultureInfo.InvariantCulture, out int epochs))
                throw new InvalidOperationException("학습 에폭을 정수로 입력하세요.");
            var request = new
            {
                kind = "vlm_job", action, model = model?.Id, project_path = workspace.ProjectPath,
                data = DataPath.Text.Trim(), output = OutputPath.Text.Trim(), @base = BasePath.Text.Trim(),
                adapter = AdapterPath.Text.Trim(), reference = ReferencePath.Text.Trim(), image = ImagePath.Text.Trim(),
                roi = action is "review" or "compare" ? Coordinates() : null,
                classes = Classes.Text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                epochs, bits = Bits.SelectedIndex == 0 ? 4 : 8, budget = (Budget.SelectedItem as BudgetOption)?.Value,
                explain = Explain.IsChecked == true, allow_download = Downloads.IsChecked == true,
                setup_python = SetupPython.Text.Trim(), binary = Binary.Text.Trim(), weights = Weights.Text.Trim(),
                normal = NormalClass.Text.Trim(),
            };
            running = true;
            PathsPanel.IsEnabled = false;
            OpenResultButton.IsEnabled = false;
            resultFolder = "";
            Log.Clear();
            ComparisonRows.ItemsSource = null;
            Message.Text = "VLM 실행 중";
            var result = await workspace.RunWorkspaceJobAsync(request, "VLM 작업 중", ReadEvent);
            SetResult(Field(result.Output, "result_path"));
            if (action == "train" && Directory.Exists(resultFolder))
                AdapterPath.Text = resultFolder;
            if (result.Output.TryGetProperty("report", out var report))
                ShowComparison(report);
            Message.Text = "VLM 작업 완료";
        }
        catch (Exception error)
        {
            Message.Text = error.Message;
        }
        finally
        {
            running = false;
            PathsPanel.IsEnabled = true;
        }
    }

    private void ReadEvent(JsonElement item)
    {
        var args = item.GetProperty("args");
        if (args.GetArrayLength() == 0)
            return;
        switch (Field(item, "event"))
        {
            case "log_message":
                AddLog(args[0].GetString() ?? "");
                break;
            case "vlm_comparison":
                ShowComparison(args[0]);
                break;
        }
    }

    private void ShowComparison(JsonElement report)
    {
        ComparisonRows.ItemsSource = report.GetProperty("models").EnumerateObject().Select(item =>
        {
            var row = item.Value;
            return new ComparisonRow(Field(row.GetProperty("candidate"), "title"),
                $"{Display(row, "correct")}/{Display(row, "evaluated")}", Display(row, "false_accept"),
                Display(row, "false_reject"), Display(row, "abstain"), Display(row, "p50_ms"),
                Display(row, "p95_ms"), row.GetProperty("complete").GetBoolean() ? "완료" : "로그 확인");
        }).ToArray();
    }

    private void AddLog(string value)
    {
        Log.AppendText(value + Environment.NewLine);
        if (Log.Text.Length > 96_000)
            Log.Text = Log.Text[^64_000..];
        Log.ScrollToEnd();
    }

    private void SetResult(string path)
    {
        resultFolder = Directory.Exists(path) ? path : "";
        OpenResultButton.IsEnabled = resultFolder.Length > 0;
    }

    private void OpenResult(object sender, RoutedEventArgs e)
    {
        if (resultFolder.Length == 0)
            return;
        try { Process.Start(new ProcessStartInfo(resultFolder) { UseShellExecute = true }); }
        catch (Exception error) { Message.Text = error.Message; }
    }

    private async void Cancel(object sender, RoutedEventArgs e)
    {
        if (running && workspace is not null)
            await workspace.CancelAsync();
    }

    private static string Field(JsonElement row, string key) =>
        row.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";

    private static string Display(JsonElement row, string key) =>
        row.TryGetProperty(key, out var value) && value.ValueKind != JsonValueKind.Null ? value.ToString() : "—";
}
