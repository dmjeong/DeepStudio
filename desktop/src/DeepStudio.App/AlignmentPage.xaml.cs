using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class AlignmentPage : UserControl
{
    private sealed class Entry
    {
        public string File { get; set; } = "";
        public string Split { get; set; } = "train";
        public List<double[]> Points { get; set; } = [];
        [JsonIgnore] public bool Reference { get; set; }
        [JsonIgnore] public string Name => Path.GetFileName(File);
        [JsonIgnore] public string Group => Reference ? "★ 기준" : CultureInfo.InvariantCulture.TextInfo.ToTitleCase(Split);
        [JsonIgnore] public string Done => Points.Count + "점";
    }

    private sealed class Dataset
    {
        public int Version { get; set; } = 1;
        public int Count { get; set; } = 5;
        public string Reference { get; set; } = "";
        public List<Entry> Items { get; set; } = [];
        public string LastModel { get; set; } = "";
        public string Score { get; set; } = "0.5";
        public string Tolerance { get; set; } = "3";
    }

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web) { WriteIndented = true };
    private Workspace workspace = null!;
    private string folder = "", output = "";
    private string Manifest => Path.Combine(folder, "alignment.json");
    private string? saved;
    private Dataset data = new();
    private bool updating;
    private Entry? Current => Files.SelectedItem as Entry;
    private string SourceFile(Entry e) => Path.GetFullPath(e.File, folder);

    public AlignmentPage()
    {
        InitializeComponent();
        Count.ItemsSource = Enumerable.Range(3, 10).ToArray();
        Count.SelectedItem = 5;
    }

    internal void Attach(Workspace owner) => workspace = owner;

    private void Error(Exception ex)
    {
        Status.Text = ex.Message;
        Log.AppendText(ex.Message + Environment.NewLine);
        Log.ScrollToEnd();
    }

    private void OpenFolder(object sender, RoutedEventArgs args)
    {
        var dialog = new OpenFolderDialog { Title = "위치 정렬 작업 폴더 (새 폴더 또는 alignment.json이 있는 폴더)" };
        if (dialog.ShowDialog(Window.GetWindow(this)) == true)
            try { LoadFolder(dialog.FolderName); } catch (Exception ex) { Error(ex); }
    }

    private void LoadFolder(string path)
    {
        var file = Path.Combine(path, "alignment.json");
        var text = File.Exists(file) ? File.ReadAllText(file) : null;
        var next = text == null ? new Dataset() : JsonSerializer.Deserialize<Dataset>(text, Json);
        if (next == null || next.Version != 1 || next.Count is < 3 or > 12 || next.Items == null ||
            next.Items.Any(e => e == null || string.IsNullOrWhiteSpace(e.File) ||
                e.Split is not ("train" or "val" or "test") || e.Points == null ||
                e.Points.Count > next.Count || e.Points.Any(p => p == null || p.Length != 2 || !p.All(double.IsFinite))) ||
            next.Items.Select(e => Path.GetFullPath(e.File, path)).Distinct(StringComparer.OrdinalIgnoreCase).Count() != next.Items.Count)
            throw new InvalidDataException("alignment.json의 형식이나 기준점 목록을 확인하세요.");
        var last = string.IsNullOrWhiteSpace(next.LastModel) ? "" : Path.GetFullPath(next.LastModel, path);
        updating = true;
        try
        {
            folder = path;
            saved = text;
            data = next;
            output = "";
            WorkPath.ToolTip = WorkPath.Text = path;
            Count.SelectedItem = data.Count;
            Model.Text = last;
            KeyPath.Clear();
            Score.Text = data.Score;
            Tolerance.Text = data.Tolerance;
            Log.Clear();
            Files.ItemsSource = data.Items;
            Files.SelectedIndex = 0;
            RefreshList();
        }
        finally { updating = false; }
        Status.Text = "점은 자동 저장됩니다. 같은 위치를 같은 번호로 지정하세요.";
        DisplayFile();
    }

    private void Save()
    {
        if (folder.Length == 0) throw new InvalidOperationException("먼저 정렬 작업 폴더를 열어 주세요.");
        data.LastModel = string.IsNullOrWhiteSpace(Model.Text) ? "" : Path.GetRelativePath(folder, Model.Text.Trim());
        data.Score = Score.Text;
        data.Tolerance = Tolerance.Text;
        string json = JsonSerializer.Serialize(data, Json);
        if ((File.Exists(Manifest) ? File.ReadAllText(Manifest) : null) != saved)
            throw new IOException("다른 창에서 정렬 작업을 변경했습니다. 작업 폴더를 다시 열어 주세요.");
        if (json == saved) return;
        string staging = Manifest + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(staging, json);
            File.Move(staging, Manifest, true);
            saved = json;
        }
        finally { if (File.Exists(staging)) File.Delete(staging); }
    }

    private void SaveEdit(string status)
    {
        try { Save(); Status.Text = status; }
        catch (Exception ex) { Error(new IOException("변경이 저장되지 않았습니다. " + ex.Message)); }
        RefreshList();
    }

    private void RefreshList()
    {
        foreach (var entry in data.Items) entry.Reference = entry.File == data.Reference;
        Count.IsEnabled = !data.Items.Any(e => e.Points.Count > 0);
        int Total(string split) => data.Items.Count(e => e.Split == split);
        Counts.Text = $"Train {Total("train")}     Val {Total("val")}     Test {Total("test")}";
        RefName.Text = string.IsNullOrEmpty(data.Reference) ? "기준 미지정" : "★ 기준  " + Path.GetFileName(data.Reference);
        Files.Items.Refresh();
    }

    private void ImportFiles(object sender, RoutedEventArgs args)
    {
        if (folder.Length == 0) { OpenFolder(sender, args); if (folder.Length == 0) return; }
        var dialog = new OpenFileDialog { Multiselect = true, Filter = "영상|*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff" };
        if (dialog.ShowDialog(Window.GetWindow(this)) == true)
            try { AddFiles(dialog.FileNames); } catch (Exception ex) { Error(ex); }
    }

    private void AddFiles(string[] paths)
    {
        var known = data.Items.Select(SourceFile).ToHashSet(StringComparer.OrdinalIgnoreCase);
        int start = data.Items.Count;
        foreach (string file in paths)
            if (known.Add(file)) data.Items.Add(new Entry { File = Path.GetRelativePath(folder, file) });
        int added = data.Items.Count - start;
        SaveEdit($"{added}장 추가 · Val과 Test 영상을 선택한 뒤 목록 아래에서 용도를 바꾸세요.");
        if (added > 0) { Files.SelectedIndex = start; Files.ScrollIntoView(Current); }
    }

    private void Assign(object sender, RoutedEventArgs args)
    {
        string group = (string)((Button)sender).Tag;
        foreach (Entry e in Files.SelectedItems)
        {
            e.Split = group;
            if (e.File == data.Reference && group != "train") data.Reference = "";
        }
        SaveEdit("영상 용도 저장 완료");
    }

    private void RemoveFiles(object sender, RoutedEventArgs args)
    {
        var removing = Files.SelectedItems.Cast<Entry>().ToArray();
        if (removing.Length == 0 || MessageBox.Show(Window.GetWindow(this),
            $"선택한 {removing.Length}장의 정렬 라벨을 지우고 목록에서 제외합니다. 원본 영상은 유지됩니다.",
            "목록 제외", MessageBoxButton.OKCancel) != MessageBoxResult.OK) return;
        foreach (var entry in removing)
        {
            if (entry.File == data.Reference) data.Reference = "";
            data.Items.Remove(entry);
        }
        SaveEdit("영상 목록에서 제외했습니다.");
        Files.SelectedIndex = 0;
        DisplayFile();
    }

    private void UseReference(object sender, RoutedEventArgs args)
    {
        if (Current is not { Split: "train" } entry || entry.Points.Count != data.Count)
        {
            Status.Text = $"기준은 정답 {data.Count}개를 모두 지정한 Train 영상에서 선택하세요.";
            return;
        }
        data.Reference = entry.File;
        SaveEdit("기준 저장 완료 · 학습한 모델에는 학습 당시의 기준점이 유지됩니다.");
    }

    private void CountChanged(object sender, SelectionChangedEventArgs args)
    {
        if (updating || Count.SelectedItem is not int count) return;
        data.Count = count;
        if (folder.Length > 0) SaveEdit("기준점 수를 저장했습니다.");
        Draw();
    }

    private void FileChanged(object sender, SelectionChangedEventArgs args)
    {
        if (!updating) DisplayFile();
    }

    private void OpenOutput(object sender, RoutedEventArgs args)
    {
        var path = Directory.Exists(output) ? output : Path.Combine(folder, "alignment-runs");
        if (folder.Length == 0 || !Directory.Exists(path)) { Status.Text = "아직 저장한 결과가 없습니다."; return; }
        try { Process.Start(new ProcessStartInfo(path) { UseShellExecute = true }); }
        catch (Exception ex) { Error(ex); }
    }
}
