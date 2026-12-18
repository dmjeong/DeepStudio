using System.Security.Cryptography;
using DeepVisionStudio;

if (args.Length != 4)
    throw new ArgumentException("Expected fixture export directory, BGR image buffer, width and height.");

string exports = Path.GetFullPath(args[0]);
byte[] image = File.ReadAllBytes(args[1]);
int width = int.Parse(args[2]);
int height = int.Parse(args[3]);
if (image.Length != checked(width * height * 3))
    throw new ArgumentException("The image does not match the supplied BGR dimensions.");

using var reference = VisionSession.Open(Path.Combine(exports, "model.json"), "onnxruntime", numThreads: 1);
byte[] key = File.ReadAllBytes(Path.Combine(exports, "model.key"));
VisionSession loaded;
try
{
    loaded = VisionSession.OpenEncrypted(Path.Combine(exports, "model.dvsenc"), key, numThreads: 1);
}
finally
{
    CryptographicOperations.ZeroMemory(key);
}
using (loaded)
{
    SegmentationResult expected = reference.InferSegmentation(image, width, height, 3);
    SegmentationResult actual = loaded.InferSegmentation(image, width, height, 3);
    if (actual.Width != width || actual.Height != height || actual.Classes != 2 ||
        actual.Mask.Length != width * height || !expected.Mask.AsSpan().SequenceEqual(actual.Mask))
        throw new InvalidDataException("Encrypted C# segmentation output differs from its plain reference.");
}
Console.WriteLine("PASS: C# SDK read the WPF export and returned the original-size mask with exact parity.");
