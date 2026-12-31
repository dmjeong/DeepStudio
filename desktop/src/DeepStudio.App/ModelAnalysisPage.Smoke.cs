using System.IO;
using System.Text.Json;
using System.Windows;

namespace DeepStudio.App;

public partial class ModelAnalysisPage
{
    internal async Task VerifyHistoryAsync(string csvPath)
    {
        await ActivateAsync();
        if (selected.Count != 2 || EpochTable.Items.Count == 0 || Scores.Items.Count == 0)
            throw new InvalidDataException($"두 학습 실행의 지표가 없습니다. {Note.Text}");
        VerifyLogSelection(1);
        string input = Path.Combine(Path.GetDirectoryName(csvPath)!, "data", "images", "val", "0.png");
        var scan = await workspace!.RunWorkspaceJobAsync(new
        {
            kind = "layer_view", project_path = workspace.ProjectPath, project_digest = workspace.DatasetDigest,
            source = Identifier(selected[0].Key), image = input, tile = 0, threads = 1
        }, "기준 Best 레이어 검사");
        var images = scan.Output.GetProperty("previews");
        if (images.GetArrayLength() < 5 || !images.EnumerateArray().All(x => File.Exists(Text(x, "path"))))
            throw new InvalidDataException("분할 Best의 원본, 정답, 예측 또는 특징 지도가 누락되었습니다.");
        using var old = JsonDocument.Parse("""{"series":{"val_loss":[[1,0.2],[2147483648,1],[0,5],[3,null]]}}""");
        var points = Points(old.RootElement, "val_loss");
        if (points.Count != 2 || points[1] != .2 || points[3] is not null)
            throw new InvalidDataException("손상된 에폭을 제외할 때 정상 기록이 바뀌었습니다.");
        if (await WriteHistoryAsync(csvPath) != 2 || !File.Exists(csvPath))
            throw new InvalidDataException("전체 학습 CSV를 저장하지 못했습니다.");
        Reset();
        if (EpochTable.Columns.Count != 0 || Scores.Columns.Count != 0 || Settings.Columns.Count != 0 ||
            Logs.Text.Length != 0 || BestCsv.IsEnabled || Journal.IsEnabled)
            throw new InvalidDataException("프로젝트 전환 후 이전 실행의 열이나 로그가 남았습니다.");
    }

    private void VerifyLogSelection(int index)
    {
        static string Body(string text) => text.ReplaceLineEndings("\n").TrimEnd();
        LogRun.SelectedIndex = index;
        var run = comparison!.Value.GetProperty("comparison")[index];
        LogView.SelectedIndex = 1;
        var saved = JsonSerializer.Serialize(run.GetProperty("config_snapshot"), Pretty);
        if (!Journal.IsEnabled || !Body(Logs.Text).EndsWith(Body(saved), StringComparison.Ordinal))
            throw new InvalidDataException("선택한 실행의 로그 폴더 또는 학습 설정이 다릅니다.");
        LogView.SelectedIndex = 0;
        string messages = Body(Text(run, "messages"));
        if (messages.Length == 0 || LogEntry is not { } entry || Text(entry, "job_id") != selected[index].Key.Job ||
            Text(entry, "run_id") != selected[index].Key.Id ||
            !Body(Logs.Text).EndsWith(messages, StringComparison.Ordinal))
            throw new InvalidDataException("선택한 실행의 보관 로그가 다릅니다.");
    }

    internal async Task VerifyComparisonAsync(string csv)
    {
        await ActivateAsync();
        if (history.Length != 3 || selected.Select(r => r.Model).Distinct().Count() != 2 ||
            comparison is null || !SaveReport.IsEnabled)
            throw new InvalidDataException($"모델별 실행 선택 실패 ({history.Length}회). {Note.Text}");

        Search.Text = selected[0].Model;
        if (RunList.Items.Count == 0 || RunList.Items.Count == history.Length)
            throw new InvalidDataException("모델명 검색이 적용되지 않았습니다.");
        Search.Clear();
        selected.Clear();
        selected.AddRange(history);
        await SelectionChangedAsync();
        if (Scoreboard.Items.Count != 3 || Chart.SeriesCount != 3 || Scores.Items.Count == 0 ||
            EpochTable.Items.Count != 8 || CurveMetric.SelectedItem is not Metric { Id: "val_loss" })
            throw new InvalidDataException($"세 실행의 Best 또는 검증 손실이 누락됐습니다. {Note.Text}");

        CurveMetric.SelectedItem = CurveMetric.Items.OfType<Metric>().First(m => m.Id == BothLosses);
        if (Chart.SeriesCount != 6 || EpochTable.Columns.Count != 7 || EpochTable.Items.Count != 8)
            throw new InvalidDataException("동시 손실 비교에서 실행별 학습 또는 검증 기록이 빠졌습니다.");
        ScoreMetric.SelectedItem = ScoreMetric.Items.OfType<Metric>().First(m => m.Id == "val_loss");
        if (LossColumn.Visibility != Visibility.Collapsed)
            throw new InvalidDataException("검증 손실이 표에 중복 표시됩니다.");
        ScoreMetric.SelectedItem = ScoreMetric.Items.OfType<Metric>().First(m => m.Id == "mIoU");
        Reference.SelectedIndex = 1;
        ShowDelta.IsChecked = true;
        var rows = Scoreboard.Items.Cast<BoardRow>().ToArray();
        if (!rows[1].Baseline || rows.Any(row => row.RawScore is null ||
            row.RawDelta != row.RawScore - rows[1].RawScore) || Scores.Columns.Count != 4)
            throw new InvalidDataException("기준을 바꾼 뒤 mIoU 차이가 잘못 계산됐습니다.");
        ShowDelta.IsChecked = false;
        OnlyChanges.IsChecked = true;
        if (Settings.Items.Count == 0 || !Scores.Items.OfType<SheetRow>().Any(row => row.Label.Contains("crack")))
            throw new InvalidDataException("서로 다른 설정 또는 클래스별 수치가 누락됐습니다.");
        VerifyLogSelection(2);
        WriteComparison(csv);
        string text = File.ReadAllText(csv);
        if (!text.Contains("mIoU · B 대비") || !text.Contains("에폭 8") ||
            selected.Any(run => !text.Contains(run.Key.Id)) || !CsvText("=SUM(A1)").StartsWith("\"'="))
            throw new InvalidDataException("선택한 학습 실행의 비교 CSV를 검증하지 못했습니다.");
    }
}
