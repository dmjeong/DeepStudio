using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace DeepStudio.App;

internal sealed record DraftOrigin(string Project, string Image, string Task, string Revision, string ClassContract, long Size, long Modified)
{
    internal static DraftOrigin Read(string project, string image, string task, string revision, string classContract)
    {
        var info = new FileInfo(image);
        return new(project, image, task, revision, classContract, info.Length, info.LastWriteTimeUtc.Ticks);
    }
}

internal sealed record DraftBox(int ClassId, double[] Coordinates);
internal sealed record AnnotationDraft(DraftOrigin Origin, byte[]? Pixels, DraftBox[]? Boxes)
{
    internal static string Location(string directory, DraftOrigin origin)
    {
        byte[] identity = Encoding.UTF8.GetBytes($"{origin.Project.ToUpperInvariant()}\0{origin.Image.ToUpperInvariant()}\0{origin.Task}");
        return Path.Combine(directory, $"{Convert.ToHexString(SHA256.HashData(identity))}.json");
    }

    internal void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write))
            {
                JsonSerializer.Serialize(stream, this);
                stream.Flush(flushToDisk: true);
            }
            File.Move(temporary, path, overwrite: true);
        }
        finally { File.Delete(temporary); }
    }

    internal static AnnotationDraft Restore(string path, DraftOrigin current)
    {
        using var input = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
        if (input.Length > 64 * 1024 * 1024)
            throw new InvalidDataException("초안 크기가 한도를 초과합니다.");
        var draft = JsonSerializer.Deserialize<AnnotationDraft>(input);
        if (draft is null || draft.Origin != current || (draft.Pixels is null) == (draft.Boxes is null))
            throw new InvalidDataException("초안 저장 후 원본·정답·클래스가 변경됐습니다. 기존 정답은 그대로 유지됩니다.");
        return draft;
    }
}
