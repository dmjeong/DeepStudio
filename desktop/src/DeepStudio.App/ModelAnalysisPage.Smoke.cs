using System.IO;

namespace DeepStudio.App;

public partial class ModelAnalysisPage
{
    internal async Task VerifyHistoryAsync(string csvPath)
    {
        await ActivateAsync();
        if (selected.Count != 2 || EpochTable.Items.Count == 0 || Scores.Items.Count == 0)
            throw new InvalidDataException($"두 학습 실행의 지표가 없습니다. {Note.Text}");
        LogRun.SelectedIndex = 1;
        LogView.SelectedIndex = 1;
        if (!Journal.IsEnabled || !Logs.Text.Contains(selected[1].Key.Id) || !Logs.Text.Contains("training"))
            throw new InvalidDataException("선택한 실행의 보관 로그 또는 원본 학습 설정이 없습니다.");
        LogView.SelectedIndex = 0;
        if (await WriteHistoryAsync(csvPath) != 2 || !File.Exists(csvPath))
            throw new InvalidDataException("전체 학습 CSV를 저장하지 못했습니다.");
        Reset();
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
        LogRun.SelectedIndex = 2;
        if (!Logs.Text.Contains(selected[2].Key.Id) || !Journal.IsEnabled)
            throw new InvalidDataException("세 번째 실행의 로그가 연결되지 않았습니다.");
        WriteComparison(csv);
        string text = File.ReadAllText(csv);
        if (!text.Contains("mIoU · B 대비") || !text.Contains("에폭 8") ||
            selected.Any(run => !text.Contains(run.Key.Id)) || !CsvText("=SUM(A1)").StartsWith("\"'="))
            throw new InvalidDataException("선택한 학습 실행의 비교 CSV를 검증하지 못했습니다.");
    }
}
