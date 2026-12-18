using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;

namespace DeepStudio.App;

public partial class ModelAnalysisPage
{
    // Excel reads quoted formulas as executable cells. Protect user-provided names and
    // configuration values, while keeping actual measured numbers numeric.
    private static string CsvText(string value)
    {
        if (value.TrimStart() is [('=' or '+' or '-' or '@'), ..])
            value = "'" + value;
        return "\"" + value.Replace("\"", "\"\"") + "\"";
    }

    private void WriteComparison(string file)
    {
        if (comparison is not { } result || selected.Count == 0)
            throw new InvalidOperationException("저장할 비교 결과를 불러오세요.");
        var target = Path.GetFullPath(file);
        string temp = target + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var output = new StreamWriter(temp, false, new UTF8Encoding(true)))
                WriteRows(output, result);
            File.Move(temp, target, true);
        }
        finally { File.Delete(temp); }
    }

    private void WriteRows(TextWriter output, JsonElement result)
    {
        static string Real(double? number) => number?.ToString("R", CultureInfo.InvariantCulture) ?? "";
        void Row(string group, string key, IEnumerable<string> values) =>
            output.WriteLine($"{CsvText(group)},{CsvText(key)},{string.Join(",", values)}");

        var board = BoardRows().ToArray();
        Row("구분", "항목", board.Select(b => CsvText(b.Choice.Title)));
        Row("실행", "시작 시간", selected.Select(r => CsvText(r.Started)));
        Row("실행", "실행 ID", selected.Select(r => CsvText(r.Key.Id)));
        Row("실행", "작업 ID", selected.Select(r => CsvText(r.Key.Job)));
        Row("실행", "상태", selected.Select(r => CsvText(r.State)));
        Row("실행", "평가 조건", selected.Select(r => CsvText(r.Scope)));
        Row("실행", "검증 데이터 확인", selected.Select(_ => CsvText(ScopeNotice.Text)));
        Row("실행", "학습 시간 (초)", selected.Select(r => Real(r.Seconds)));
        Row("Best", "저장 기준", selected.Select(r => CsvText(r.Criterion)));
        Row("Best", "에폭", selected.Select(r => r.Best > 0 ? r.Best.ToString() : ""));
        if (ScoreKey.Length > 0)
            Row("비교", $"{ScoreKey} · {board[Baseline].Letter} 대비", board.Select(b => Real(b.RawDelta)));

        foreach (var score in result.GetProperty("score_rows").EnumerateArray())
            Row("Best", Text(score, "label"), score.GetProperty("numbers").EnumerateArray().Select(v => Real(Numeric(v))));
        foreach (var row in result.GetProperty("setting_rows").EnumerateArray())
        {
            var recorded = row.GetProperty("recorded");
            Row("설정", Text(row, "label"), Values(row).Select((value, i) =>
                recorded[i].GetBoolean() ? CsvText(value) : ""));
        }
        foreach (string metric in Map(result, "metric_labels").Keys.Order())
        {
            var series = result.GetProperty("comparison").EnumerateArray().Select(run => Points(run, metric)).ToArray();
            foreach (int epoch in series.SelectMany(map => map.Keys).Distinct().Order())
                Row($"에폭 {epoch}", metric, series.Select(map => Real(map.GetValueOrDefault(epoch))));
        }
    }
}
