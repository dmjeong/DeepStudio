using System.IO;
using System.Text.Json;

namespace DeepStudio.App;

public partial class DatasetPage
{
    // Called by VerifyEditorAsync with the synthetic segmentation fixture.
    private void VerifyImageBatch()
    {
        if (!BatchImagesButton.IsEnabled || !ImportFolderButton.IsEnabled || loadedImage is null)
            throw new InvalidDataException("편집 전 폴더 추가나 일괄 편집을 시작할 수 없습니다.");
        var files = FolderImagePaths(Path.GetDirectoryName(loadedImage.Path)!);
        if (!files.Contains(loadedImage.Path, StringComparer.OrdinalIgnoreCase) ||
            files.Any(path => Path.GetDirectoryName(path) != Path.GetDirectoryName(loadedImage.Path)))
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
        foreach (string task in new[] { "detect", "obb" })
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
        Reject(() => PrepareBatch("segment", "train", both, "reclass", fromClass: "scratch", toClass: "crack"));
        Reject(() => PrepareBatch("detect", "train", both, "reclass", fromClass: "scratch", toClass: "scratch"));

        static void Reject(Func<BatchChange> build)
        {
            try { build(); }
            catch (InvalidDataException) { return; }
            throw new InvalidDataException("잘못된 일괄 편집을 거부하지 않았습니다.");
        }
    }
}
