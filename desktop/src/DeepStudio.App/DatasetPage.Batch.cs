using System.IO;

namespace DeepStudio.App;

public partial class DatasetPage
{
    private static string[] FolderImagePaths(string directory) =>
        Directory.EnumerateFiles(directory, "*", SearchOption.TopDirectoryOnly)
            .Where(path => Path.GetExtension(path).ToLowerInvariant() is ".jpg" or ".jpeg" or ".bmp" or ".png" or ".tif" or ".tiff")
            .Order(StringComparer.OrdinalIgnoreCase).ToArray();

    // Use a separate selector. Changing the editor's current image normally reloads
    // the canvas and may offer to discard drafts. A batch must never trigger that.
    private sealed record BatchChange(object Edit, string Description);

    private static BatchChange PrepareBatch(string task, string split, DatasetImage[] selected, string action,
        string target = "", string fromClass = "", string toClass = "")
    {
        if (selected.Length == 0 || selected.Select(row => row.Path).Distinct(StringComparer.OrdinalIgnoreCase).Count() != selected.Length)
            throw new InvalidDataException("중복 없이 이미지 한 장 이상을 선택하세요.");
        var paths = selected.Select(row => row.Path).ToArray();
        switch (action)
        {
            case "delete":
                return new(new { action, split, target_split = split, paths },
                    $"{split}의 원본 {paths.Length:N0}장과 연결된 정답을 백업 후 삭제");
            case "move":
                if (target == split || target is not ("train" or "val" or "test"))
                    throw new InvalidDataException("현재와 다른 분할을 선택하세요.");
                if (task == "anomaly" && (target == "val" || target == "train" && selected.Any(row => row.ClassName != "good")))
                    throw new InvalidDataException("이상검출 학습에는 정상(good) 이미지만 이동할 수 있습니다.");
                return new(new { action, split, target_split = target, paths },
                    $"원본 {paths.Length:N0}장과 연결된 정답을 {split} → {target} 이동");
            case "reclass":
                if (string.IsNullOrWhiteSpace(toClass))
                    throw new InvalidDataException("대상 클래스를 선택하세요.");
                if (task is "detect" or "obb" or "segment")
                {
                    if (string.IsNullOrWhiteSpace(fromClass) || fromClass == toClass)
                        throw new InvalidDataException("원래 클래스와 다른 대상 클래스를 선택하세요.");
                    return new(new { action, split, target_split = split, paths, source_class = fromClass, class_name = toClass },
                        $"{split}에서 선택한 {paths.Length:N0}장 안의 모든 '{fromClass}' 영역을 '{toClass}'(으)로 변경");
                }
                if (task != "classify" && !(task == "anomaly" && split == "test"))
                    throw new InvalidDataException("현재 작업에서는 이미지 클래스를 변경할 수 없습니다.");
                paths = selected.Where(row => row.ClassName != toClass).Select(row => row.Path).ToArray();
                if (paths.Length == 0)
                    throw new InvalidDataException("선택한 이미지가 이미 대상 클래스에 속합니다.");
                return new(new { action, split, target_split = split, paths, class_name = toClass },
                    $"{split}에서 이미지 {paths.Length:N0}장을 '{toClass}'(으)로 변경");
            default:
                throw new InvalidDataException("일괄 편집 항목을 선택하세요.");
        }
    }
}
