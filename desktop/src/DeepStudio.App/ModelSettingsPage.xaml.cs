using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ModelSettingsPage : UserControl
{
    private sealed record ModelRow(string Id, string Task, string Name, string Runtime, string Operations,
        string Version, string[] Versions, string[] Capabilities);
    private sealed record WeightRow(string Id, string Name, string Status, string Source, string Path, string Detail);

    private Workspace? workspace;
    private bool loading;
    private readonly ObservableCollection<WeightRow> weights = [];
    private string modelRoot = "";
    private string weightRoot = "";

    internal event EventHandler? CatalogChanged;

    public ModelSettingsPage()
    {
        InitializeComponent();
        WeightRows.ItemsSource = weights;
    }

    internal void Attach(Workspace context) => workspace = context;

    internal async Task ActivateAsync()
    {
        if (workspace?.Connected != true || loading)
            return;
        loading = true;
        try
        {
            var result = await workspace.RequestAsync("model_settings");
            var previous = (WeightRows.SelectedItem as WeightRow)?.Id;
            ModelRows.ItemsSource = result.GetProperty("models").EnumerateArray().Select(row =>
            {
                var capabilities = row.GetProperty("capabilities").EnumerateArray()
                    .Select(value => value.GetString() ?? "").ToArray();
                return new ModelRow(Field(row, "id"), DisplayTask(Field(row, "task")), Field(row, "name"),
                    row.GetProperty("built_in").GetBoolean() ? "내장" : "Docker",
                    string.Join(" · ", capabilities.Where(value => value is "train" or "fit" or "infer" or "export_onnx")
                        .Select(DisplayOperation)), Field(row, "version"),
                    row.GetProperty("versions").EnumerateArray().Select(value => value.GetString() ?? "").ToArray(), capabilities);
            }).ToArray();
            modelRoot = Field(result, "model_root");
            weightRoot = Field(result, "weights_root");
            ModelRootLabel.Text = modelRoot;
            WeightRootLabel.Text = weightRoot;
            var assets = result.GetProperty("assets").EnumerateArray().Select(ReadWeight).ToArray();
            weights.Clear();
            foreach (var asset in assets)
                weights.Add(asset);
            if (previous is not null)
                WeightRows.SelectedItem = weights.FirstOrDefault(item => item.Id == previous);
            string warnings = string.Join(Environment.NewLine, result.GetProperty("warnings").EnumerateArray()
                .Select(warning => warning.GetString()));
            Message.Text = warnings.Length > 0 ? warnings : $"{ModelRows.Items.Count}개 모델";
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

    private async void Refresh(object sender, RoutedEventArgs e) => await ActivateAsync();

    private async void InstallPack(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || loading)
            return;
        var pick = new OpenFileDialog
        {
            Title = "서명된 모델 팩 선택",
            Filter = "DeepStudio 모델 팩 (*.dvmodel)|*.dvmodel",
        };
        if (pick.ShowDialog(Window.GetWindow(this)) != true)
            return;
        string? message = null;
        try
        {
            var result = await workspace.RunWorkspaceJobAsync(
                new { kind = "model_settings_job", action = "pack_install", path = pick.FileName, trust_store = trustStore },
                "모델 팩 검증 및 설치 중");
            message = $"{Field(result.Output, "id")} {Field(result.Output, "version")} 설치 완료";
            CatalogChanged?.Invoke(this, EventArgs.Empty);
            await ActivateAsync();
        }
        catch (Exception error)
        {
            message = error.Message;
        }
        Message.Text = message;
    }

    private async void VerifyWeight(object sender, RoutedEventArgs e)
    {
        if (WeightRows.SelectedItem is WeightRow selected)
            await UpdateWeightAsync(selected, "verify", null);
    }

    private async void PrepareWeight(object sender, RoutedEventArgs e)
    {
        if (WeightRows.SelectedItem is WeightRow selected && selected.Source.Length != 0)
            await UpdateWeightAsync(selected, "weights_prepare", null);
    }

    private async void ImportWeight(object sender, RoutedEventArgs e)
    {
        if (WeightRows.SelectedItem is not WeightRow selected || workspace?.CanEdit != true || loading)
            return;
        var pick = new OpenFileDialog
        {
            Title = $"가중치 선택 · {selected.Name}",
            Filter = "가중치 (*.pth;*.pt;*.safetensors;*.tar)|*.pth;*.pt;*.safetensors;*.tar|모든 파일|*.*",
        };
        if (pick.ShowDialog(Window.GetWindow(this)) == true)
            await UpdateWeightAsync(selected, "weights_import", pick.FileName);
    }

    private async Task UpdateWeightAsync(WeightRow selected, string action, string? path)
    {
        if (workspace?.CanEdit != true || loading)
            return;
        try
        {
            var result = await workspace.RunWorkspaceJobAsync(
                new { kind = "model_settings_job", action, path, asset_id = selected.Id },
                action == "weights_prepare" ? "공식 사전학습 가중치 준비 중" : "사전학습 가중치 확인 중");
            var updated = ReadWeight(result.Output.GetProperty("assets")[0]);
            int index = weights.IndexOf(selected);
            if (index >= 0)
            {
                weights[index] = updated;
                WeightRows.SelectedItem = updated;
            }
            Message.Text = updated.Detail.Length > 0 ? updated.Detail : $"{updated.Id} · {updated.Status}";
            CatalogChanged?.Invoke(this, EventArgs.Empty);
        }
        catch (Exception error)
        {
            Message.Text = error.Message;
        }
    }

    private void WeightChanged(object sender, SelectionChangedEventArgs e)
    {
        if (SelectedWeightLabel is not null)
            SelectedWeightLabel.Text = WeightRows.SelectedItem is WeightRow row
                ? string.Join(" · ", new[] { row.Path, row.Source }.Where(value => value.Length > 0)) : "";
    }

    private void CopySource(object sender, RoutedEventArgs e)
    {
        if (WeightRows.SelectedItem is WeightRow row && row.Source.Length > 0)
        {
            try
            {
                Clipboard.SetText(row.Source);
                Message.Text = "공식 가중치 주소를 복사했습니다.";
            }
            catch (System.Runtime.InteropServices.ExternalException error)
            {
                Message.Text = error.Message;
            }
        }
    }

    private void OpenModels(object sender, RoutedEventArgs e) => OpenFolder(modelRoot);
    private void OpenWeights(object sender, RoutedEventArgs e) => OpenFolder(weightRoot);

    private void OpenFolder(string path)
    {
        if (path.Length == 0)
            return;
        try
        {
            Directory.CreateDirectory(path);
            Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
        }
        catch (Exception error)
        {
            Message.Text = error.Message;
        }
    }

    private static WeightRow ReadWeight(JsonElement row) => new(Field(row, "id"), Field(row, "filename"),
        Field(row, "status") switch
        {
            "ready" => "사용 가능", "present" => "파일 있음", "invalid" => "파일 오류", _ => "파일 없음",
        }, Field(row, "source"), Field(row, "path"), Field(row, "detail"));

    private static string Field(JsonElement row, string key) =>
        row.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";

    private static string DisplayTask(string task) => task switch
    {
        "classify" => "Classification", "segment" => "Segmentation", "detect" => "Object Detection",
        "anomaly" => "Anomaly Detection", _ => task,
    };

    private static string DisplayOperation(string? operation) => operation switch
    {
        "train" or "fit" => "학습", "infer" => "추론", "export_onnx" => "ONNX", _ => operation ?? "",
    };
}
