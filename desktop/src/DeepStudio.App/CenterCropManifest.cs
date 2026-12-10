using System.Globalization;
using System.IO;
using System.Text.Json;

namespace DeepStudio.App;

internal sealed record CenterCropManifest(int Width, int Height)
{
    private const int MaximumPixels = 65536;

    internal static CenterCropManifest Parse(string width, string height, int originalWidth, int originalHeight)
    {
        if (!int.TryParse(width, NumberStyles.Integer, CultureInfo.InvariantCulture, out int w) ||
            !int.TryParse(height, NumberStyles.Integer, CultureInfo.InvariantCulture, out int h) ||
            w is < 1 or > MaximumPixels || h is < 1 or > MaximumPixels)
            throw new ArgumentException("ROI 가로와 세로는 1~65,536 px 사이의 정수입니다.");
        if (w > originalWidth || h > originalHeight)
            throw new ArgumentException($"ROI {w:N0}×{h:N0} px가 원본 {originalWidth:N0}×{originalHeight:N0} px보다 큽니다.");
        return new(w, h);
    }

    internal (int Left, int Top) TopLeft(int originalWidth, int originalHeight) =>
        ((originalWidth - Width) / 2, (originalHeight - Height) / 2);

    internal void Save(string path)
    {
        string target = Path.GetFullPath(path);
        string folder = Path.GetDirectoryName(target) ?? throw new ArgumentException("ROI 설정 폴더가 없습니다.");
        string staged = Path.Combine(folder, $".{Guid.NewGuid():N}.tmp");
        try
        {
            var document = new { center_crop = new { width = Width, height = Height } };
            File.WriteAllBytes(staged, JsonSerializer.SerializeToUtf8Bytes(document, new JsonSerializerOptions { WriteIndented = true }));
            File.Move(staged, target, overwrite: true);
        }
        finally
        {
            File.Delete(staged);
        }
    }
}
