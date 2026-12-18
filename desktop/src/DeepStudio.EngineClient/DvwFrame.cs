using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace DeepStudio.EngineClient;

internal static class DvwFrame
{
    private const int PrefixSize = 16;
    internal const int MaxHeaderSize = 64 * 1024;
    internal const int MaxPayloadSize = 64 * 1024 * 1024;
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);

    internal static async Task WriteAsync(
        Stream stream, byte[] header, byte[] payload, CancellationToken cancellationToken)
    {
        if (header.Length > MaxHeaderSize || payload.Length > MaxPayloadSize)
            throw new ArgumentException("Request exceeds the DVW1 frame limits.");

        byte[] prefix = new byte[PrefixSize];
        "DVW1"u8.CopyTo(prefix);
        BinaryPrimitives.WriteUInt32LittleEndian(prefix.AsSpan(4), (uint)header.Length);
        BinaryPrimitives.WriteUInt64LittleEndian(prefix.AsSpan(8), (ulong)payload.Length);
        await stream.WriteAsync(prefix, cancellationToken).ConfigureAwait(false);
        await stream.WriteAsync(header, cancellationToken).ConfigureAwait(false);
        if (payload.Length != 0)
            await stream.WriteAsync(payload, cancellationToken).ConfigureAwait(false);
        await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
    }

    internal static async Task<EngineReply> ReadAsync(Stream stream, CancellationToken cancellationToken)
    {
        byte[] prefix = new byte[PrefixSize];
        await stream.ReadExactlyAsync(prefix, cancellationToken).ConfigureAwait(false);
        if (!prefix.AsSpan(0, 4).SequenceEqual("DVW1"u8))
            throw new InvalidDataException("Invalid DVW1 frame magic.");

        uint headerLength = BinaryPrimitives.ReadUInt32LittleEndian(prefix.AsSpan(4));
        ulong payloadLength = BinaryPrimitives.ReadUInt64LittleEndian(prefix.AsSpan(8));
        if (headerLength is 0 or > MaxHeaderSize || payloadLength > MaxPayloadSize)
            throw new InvalidDataException("Invalid DVW1 frame size.");

        byte[] header = new byte[(int)headerLength];
        byte[] payload = new byte[(int)payloadLength];
        await stream.ReadExactlyAsync(header, cancellationToken).ConfigureAwait(false);
        if (payload.Length != 0)
            await stream.ReadExactlyAsync(payload, cancellationToken).ConfigureAwait(false);

        JsonElement parsedHeader = ParseJson(header);
        if (parsedHeader.ValueKind != JsonValueKind.Object || ReadString(parsedHeader, "type") is null)
            throw new InvalidDataException("DVW1 header must be an object with a type.");
        return new EngineReply(parsedHeader, payload.Length == 0 ? null : ParseJson(payload));
    }

    internal static string? ReadString(JsonElement element, string name) =>
        element.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;

    private static JsonElement ParseJson(byte[] bytes)
    {
        try
        {
            StrictUtf8.GetCharCount(bytes);
            using JsonDocument parsed = JsonDocument.Parse(bytes);
            return parsed.RootElement.Clone();
        }
        catch (Exception error) when (error is JsonException or DecoderFallbackException)
        {
            throw new InvalidDataException("DVW1 frame contains invalid UTF-8 JSON.", error);
        }
    }
}
