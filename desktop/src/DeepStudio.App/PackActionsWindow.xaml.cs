using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;

namespace DeepStudio.App;

public partial class PackActionsWindow : Window
{
    private readonly Workspace workspace;
    private readonly string modelId;
    private bool running;
    private string outputPath = "";
    private readonly string displayName, activeVersion;

    internal PackActionsWindow(Workspace workspace, string modelId, string displayName, string version,
        string[] versions, string[] capabilities, JsonElement options)
    {
        this.workspace = workspace;
        this.modelId = modelId;
        activeVersion = version;
        this.displayName = displayName;
        InitializeComponent();
        PackTitle.Text = displayName;
        PackStatus.Text = $"현재 버전 {version} · {modelId}";
        Versions.ItemsSource = versions;
        Versions.SelectedItem = version;
        if (options.ValueKind == JsonValueKind.Object)
        {
            foreach (var item in options.EnumerateObject())
            {
                var field = item.Value;
                var label = Field(field, "label");
                OptionsPanel.Children.Add(new TextBlock { Text = label, VerticalAlignment = VerticalAlignment.Center });
                var box = new ComboBox
                {
                    Tag = item.Name, MinWidth = 90, Margin = new Thickness(8, 0, 14, 8),
                    ItemsSource = field.GetProperty("choices").EnumerateArray().Select(c => c.GetString()).ToArray(),
                    SelectedItem = Field(field, "default")
                };
                System.Windows.Automation.AutomationProperties.SetName(box, label);
                OptionsPanel.Children.Add(box);
            }
        }
        PackTrain.IsEnabled = capabilities.Contains("train") || capabilities.Contains("fit");
        if (capabilities.Contains("fit")) PackTrain.Content = "특징 수집";
        PackInfer.IsEnabled = capabilities.Contains("infer");
        PackExport.IsEnabled = capabilities.Contains("export_onnx");
    }

    internal bool Changed { get; private set; }

    private async void Activate(object sender, RoutedEventArgs e)
    {
        if (Versions.SelectedItem is not string version)
            return;
        var response = await ExecuteAsync(new { kind = "model_settings_job", action = "pack_activate",
                                                  model_id = modelId, version });
        if (response is null)
            return;
        Changed = true;
        PackStatus.Text = $"현재 버전 {version} · {modelId}";
        // Capability changes between versions are read from the catalog on re-entry.
        Close();
    }

    private async void Archive(object sender, RoutedEventArgs e)
    {
        if (running || MessageBox.Show(this, $"{displayName}의 모든 설치 버전을 보관 폴더로 옮기시겠습니까?",
            "모델 팩 보관", MessageBoxButton.YesNo, MessageBoxImage.Question) != MessageBoxResult.Yes)
            return;
        var response = await ExecuteAsync(new { kind = "model_settings_job", action = "pack_archive", model_id = modelId });
        if (response is null)
            return;
        Changed = true;
        MessageBox.Show(this, Field(response.Output, "path"), "보관 완료", MessageBoxButton.OK);
        Close();
    }

    private async void Run(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: string operation })
            return;
        if (string.IsNullOrEmpty(workspace.ProjectPath))
        {
            PackStatus.Text = "같은 태스크의 기존 프로젝트를 먼저 여세요.";
            return;
        }
        if (!Equals(Versions.SelectedItem, activeVersion))
        {
            PackStatus.Text = "선택한 버전을 먼저 활성화하세요.";
            return;
        }
        var options = OptionsPanel.Children.OfType<ComboBox>()
            .ToDictionary(box => (string)box.Tag, box => box.SelectedItem?.ToString());
        var response = await ExecuteAsync(new { kind = "model_settings_job", action = "pack_run",
                                                 model_id = modelId, version = activeVersion, operation, options,
                                                 project_path = workspace.ProjectPath, project_digest = workspace.DatasetDigest });
        if (response is null)
            return;
        outputPath = Field(response.Output, "work_dir");
        Results.IsEnabled = Directory.Exists(outputPath);
        if (response.Output.TryGetProperty("result", out var result))
            Append(result.ToString());
        PackStatus.Text = $"{operation} 완료";
    }

    private async Task<StudioJobResult?> ExecuteAsync(object options)
    {
        if (running || !workspace.CanEdit)
            return null;
        try
        {
            running = true;
            OptionsPanel.IsEnabled = Versions.IsEnabled = false;
            Cancellation.IsEnabled = true;
            PackStatus.Text = "모델 팩 작업 중";
            return await workspace.RunWorkspaceJobAsync(options, "모델 팩 작업 중", ReadEvent);
        }
        catch (Exception error)
        {
            PackStatus.Text = error.Message;
            return null;
        }
        finally
        {
            Cancellation.IsEnabled = false;
            running = false;
            OptionsPanel.IsEnabled = Versions.IsEnabled = true;
        }
    }

    private void ReadEvent(JsonElement item)
    {
        var args = item.GetProperty("args");
        if (Field(item, "event") == "log_message" && args.GetArrayLength() > 0)
            Append(args[0].ToString());
    }

    private void Append(string line)
    {
        Log.AppendText(line + Environment.NewLine);
        if (Log.Text.Length > 64_000)
            Log.Text = Log.Text[^48_000..];
        Log.ScrollToEnd();
    }

    private void OpenOutput(object sender, RoutedEventArgs e)
    {
        if (!Directory.Exists(outputPath))
            return;
        try { Process.Start(new ProcessStartInfo(outputPath) { UseShellExecute = true }); }
        catch (Exception error) { PackStatus.Text = error.Message; }
    }

    private async void Cancel(object sender, RoutedEventArgs e)
    {
        if (!running)
            return;
        Cancellation.IsEnabled = false;
        await workspace.CancelAsync();
    }

    private void CloseWindow(object sender, RoutedEventArgs e) => Close();

    protected override void OnClosing(CancelEventArgs e)
    {
        if (running)
        {
            PackStatus.Text = "작업을 중단하거나 완료한 뒤 닫으세요.";
            e.Cancel = true;
            return;
        }
        base.OnClosing(e);
    }

    private static string Field(JsonElement row, string key) =>
        row.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() ?? "" : "";
}
