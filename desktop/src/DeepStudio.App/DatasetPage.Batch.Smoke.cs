using System.IO;
using System.Text.Json;

namespace DeepStudio.App;

public partial class DatasetPage
{
    // Called by VerifyEditorAsync with the synthetic segmentation fixture.
    private void VerifyImageBatch()
    {
        if (!DeleteFiles.IsEnabled || !ImportFolderButton.IsEnabled || SingleFile is not { } file ||
            file.Created is null || file.Size is not > 0 || ImageSource.Source is not null)
            throw new InvalidDataException("편집 전 폴더 추가나 일괄 편집을 시작할 수 없습니다.");
        Files.SelectAll();
        if (source.Count != 2 || Files.SelectedItems.Count != source.Count || SingleFile is not null ||
            !MoveTest.IsEnabled || !MoveValidation.IsEnabled || RenameImageButton.IsEnabled || ImageSource.Source is not null)
            throw new InvalidDataException("탐색기 여러 파일 선택 시 이동·이름 변경 상태가 잘못됐습니다.");
        Files.UnselectAll();
        if (MoveTest.IsEnabled || DeleteFiles.IsEnabled)
            throw new InvalidDataException("선택을 해제했는데 이전 선택에 작업할 수 있습니다.");
        Files.SelectedItem = file;
        var files = FolderImagePaths(Path.GetDirectoryName(file.Path)!);
        if (!files.Contains(file.Path, StringComparer.OrdinalIgnoreCase) ||
            files.Any(path => Path.GetDirectoryName(path) != Path.GetDirectoryName(file.Path)))
            throw new InvalidDataException("폴더 가져오기가 현재 폴더의 이미지와 다릅니다.");

        DatasetImage first = new("good/a.png", "a.png", true, "good", false);
        DatasetImage second = new("defect/b.png", "b.png", true, "defect", false);
        DatasetImage[] both = [first, second];
        foreach (string action in new[] { "move", "delete" })
        {
            var edit = JsonSerializer.SerializeToElement(PrepareBatch("segment", "val", both, action, "test").Edit);
            if (edit.GetProperty("paths").GetArrayLength() != 2 || Text(edit, "split") != "val" ||
                Text(edit, "action") != action || Text(edit, "target_split") != (action == "move" ? "test" : "val"))
                throw new InvalidDataException("선택 묶음의 원본 또는 대상 분할이 변경됐습니다.");
        }
        var classes = JsonSerializer.SerializeToElement(PrepareBatch("classify", "test", both, "reclass", toClass: "good").Edit);
        var paths = classes.GetProperty("paths");
        if (paths.GetArrayLength() != 1 || paths[0].GetString() != second.Path || Text(classes, "class_name") != "good")
            throw new InvalidDataException("이미 대상 클래스인 이미지가 재분류 요청에 포함됐습니다.");
        foreach (string task in new[] { "detect", "obb", "segment" })
        {
            var boxes = JsonSerializer.SerializeToElement(PrepareBatch(task, "train", both, "reclass",
                fromClass: "scratch", toClass: "crack").Edit);
            if (Text(boxes, "source_class") != "scratch" || Text(boxes, "class_name") != "crack" ||
                boxes.GetProperty("paths").GetArrayLength() != 2)
                throw new InvalidDataException("박스 원본 클래스 또는 변경 대상이 잘못됐습니다.");
        }
        Reject(() => PrepareBatch("segment", "val", [], "delete"));
        Reject(() => PrepareBatch("segment", "val", [first, first], "delete"));
        Reject(() => PrepareBatch("segment", "val", both, "move", "val"));
        Reject(() => PrepareBatch("anomaly", "test", both, "move", "train"));
        Reject(() => PrepareBatch("anomaly", "train", both, "reclass", toClass: "defect"));
        Reject(() => PrepareBatch("segment", "train", both, "reclass", fromClass: "", toClass: "crack"));
        Reject(() => PrepareBatch("detect", "train", both, "reclass", fromClass: "scratch", toClass: "scratch"));

        static void Reject(Func<BatchChange> build)
        {
            try { build(); }
            catch (InvalidDataException) { return; }
            throw new InvalidDataException("잘못된 일괄 편집을 거부하지 않았습니다.");
        }
    }
}
