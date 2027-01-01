using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace DeepStudio.App;

public partial class ModelAnalysisPage
{
    private static readonly JsonSerializerOptions Pretty = new() { WriteIndented = true,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private static readonly Dictionary<string, string> CommonSettings = new()
    {
        ["effective.model_id"] = "실제 사용 모델", ["model.model_id"] = "선택 모델",
        ["training.training_mode"] = "학습 방식", ["training.epochs"] = "에폭 수",
        ["training.batch_size"] = "배치 크기", ["training.learning_rate"] = "학습률",
        ["training.optimizer"] = "옵티마이저", ["training.loss_function"] = "손실 함수",
        ["training.use_amp"] = "혼합 정밀도 (AMP)", ["training.weight_decay"] = "가중치 감쇠",
        ["training.device"] = "학습 장치", ["training.seed"] = "난수 시드",
        ["data.class_names"] = "클래스", ["data.val_dir"] = "검증 폴더",
        ["data.val_split"] = "검증 비율", ["data.input_size"] = "입력 크기",
        ["model.input_size"] = "모델 입력 크기", ["training.patch_training"] = "패치 학습",
        ["training.unet_c2psa"] = "C2PSA 선택", ["applied.unet_c2psa"] = "실제 C2PSA",
        ["training.normalization_mode"] = "정규화 선택", ["applied.normalization_mode"] = "실제 정규화",
        ["training.normalization_mean"] = "채널별 평균", ["training.normalization_std"] = "채널별 표준편차",
        ["training.validation_basis"] = "Best 평가 단위", ["training.validation_inference"] = "검증 추론 방식",
        ["training.validation_loss_basis"] = "검증 손실 기준",
        ["training.patch_ratio"] = "패치 비율"
    };

    private static string SettingLabel(string key) => CommonSettings.GetValueOrDefault(key, key);
    private static int SettingOrder(string key) => CommonSettings.ContainsKey(key) ? 0 :
        key.StartsWith("training.", StringComparison.Ordinal) ? 1 : 2;

    private JsonElement? LogEntry => comparison is { } snapshot && LogRun.SelectedItem is Choice row
        ? snapshot.GetProperty("comparison")[row.Slot] : null;

    private void ChangeLogRun(object sender, SelectionChangedEventArgs e)
    {
        if (Logs is null || LogEntry is not { } row || LogRun.SelectedItem is not Choice choice) return;
        Journal.IsEnabled = Directory.Exists(Text(row, "journal_path"));
        BestCsv.IsEnabled = File.Exists(Text(row, "best_csv"));
        string detail = LogView.SelectedIndex == 1
            ? JsonSerializer.Serialize(row.GetProperty("config_snapshot"), Pretty)
            : Text(row, "messages");
        Logs.Text = $"{choice.Title}   ·   {choice.Run.Time}\n{choice.Run.Key.Id}\n" +
                    $"{Text(row, "summary")}\n{Text(row, "scope")}\n\n{detail}";
        Logs.ScrollToHome();
    }

    private void OpenRunFile(object sender, RoutedEventArgs e)
    {
        if (LogEntry is not { } row) return;
        bool csv = sender == BestCsv;
        string path = Text(row, csv ? "best_csv" : "journal_path");
        try
        {
            if (csv ? !File.Exists(path) : !Directory.Exists(path))
                throw new FileNotFoundException("파일 위치가 변경됐습니다. 새로 고침 후 다시 확인하세요.");
            Process.Start(new ProcessStartInfo(path) { UseShellExecute = true });
        }
        catch (Exception error) { Note.Text = error.Message; }
    }

    private async Task<int> WriteHistoryAsync(string path)
    {
        var response = await workspace!.RequestAsync("training_history_csv", new { project_path = project, path });
        return response.GetProperty("runs").GetInt32();
    }

    private async void SaveEpochCsv(object sender, RoutedEventArgs e)
    {
        if (workspace?.CanEdit != true || savingHistory) return;
        var dialog = new SaveFileDialog { Filter = "CSV (*.csv)|*.csv", DefaultExt = ".csv", FileName = "training_history.csv" };
        if (dialog.ShowDialog(Window.GetWindow(this)) != true) return;
        var source = project;
        savingHistory = true;
        UpdateAvailability();
        try
        {
            int runs = await WriteHistoryAsync(dialog.FileName);
            if (source == project) Note.Text = $"{runs}개 실행의 전체 에폭과 학습 설정을 저장했습니다.  {dialog.FileName}";
        }
        catch (Exception error) { if (source == project) Note.Text = error.Message; }
        finally { savingHistory = false; UpdateAvailability(); }
    }

    private static async Task LaunchTrackingAsync(Workspace workspace, string project, CancellationToken cancellation)
    {
        var state = await workspace.RequestAsync("mlflow_start", new { project_path = project });
        var deadline = DateTime.UtcNow.AddSeconds(90);
        while (Text(state, "status") == "starting" && DateTime.UtcNow < deadline)
        {
            await Task.Delay(300, cancellation);
            state = await workspace.RequestAsync("mlflow_status");
        }
        if (Text(state, "status") != "ready")
            throw new InvalidOperationException(Text(state, "error") is { Length: > 0 } error ? error : "MLflow 시작 시간을 초과했습니다.");
        var url = new Uri(Text(state, "url"));
        if (url.Scheme != Uri.UriSchemeHttp || url.Host != "127.0.0.1")
            throw new InvalidDataException("MLflow 로컬 URL을 확인할 수 없습니다.");
        cancellation.ThrowIfCancellationRequested();
        Process.Start(new ProcessStartInfo(url.AbsoluteUri) { UseShellExecute = true });
    }
}
