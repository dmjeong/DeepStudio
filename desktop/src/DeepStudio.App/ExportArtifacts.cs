using System.IO;
using System.Text.Json;

namespace DeepStudio.App;

internal sealed record ExportArtifacts(string OutputPath, string Fp32 = "", string Fp16 = "", string Int8 = "")
{
    internal static ExportArtifacts Read(JsonElement result, bool encrypted)
    {
        string ExistingFile(string key)
        {
            string? path = result.TryGetProperty(key, out var value) && value.ValueKind == JsonValueKind.String
                ? value.GetString() : null;
            if (!File.Exists(path))
                throw new FileNotFoundException($"내보낸 파일을 찾을 수 없습니다. {key} · {path}", path);
            return path;
        }

        if (encrypted)
        {
            if (!result.TryGetProperty("encrypted", out var flag) || flag.ValueKind != JsonValueKind.True)
                throw new InvalidDataException("암호화 내보내기 완료 정보를 확인하지 못했습니다.");
            return new(ExistingFile("output_path"));
        }

        var manifest = ExistingFile("config_path");
        if (result.TryGetProperty("backend", out var backend) && backend.GetString() == "sam2")
        {
            ExistingFile("encoder_path");
            ExistingFile("decoder_path");
            return new(manifest, Fp32: manifest);
        }

        var model = ExistingFile("output_path");
        return (result.TryGetProperty("precision", out var precision) ? precision.GetString() : "float32") switch
        {
            "float32" => new(model, Fp32: manifest),
            "float16" => new(model, Fp16: manifest),
            "int8" => new(model, Int8: manifest),
            _ => throw new InvalidDataException("내보낸 모델의 정밀도를 확인할 수 없습니다."),
        };
    }
}
