using System.Text.Json;

namespace DeepStudio.EngineClient;

public sealed record EngineReply(JsonElement Header, JsonElement? Payload);

public sealed class EngineRemoteException(string code, string message) : Exception(message)
{
    public string Code { get; } = code;
}
