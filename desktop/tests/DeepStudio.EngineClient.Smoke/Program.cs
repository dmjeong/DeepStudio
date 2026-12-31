using DeepStudio.EngineClient;
using static TransportChecks;

if (args.Length != 2)
    throw new ArgumentException("Supply Python executable and DeepStudio repository root.");

string temp = Directory.CreateTempSubdirectory("dvs-wpf-smoke-").FullName;
using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(3));
CancellationToken token = deadline.Token;
try
{
    await PreviewCacheChecks.RunAsync();
    await PythonChecks.RunAsync(args[0], temp);
    await RunAsync(args[0], temp, token);
    Console.WriteLine("DVW1 transport checks passed.");

    await using var connection = EngineConnection.Start(args[0], args[1], Path.Combine(temp, "작업 상태"));
    try
    {
        EngineReply reply = await connection.SendAsync("hello", new { protocol_version = 1 }, token);
        var hello = reply.Payload!.Value;
        Require(hello.GetProperty("protocol").GetString() == "DVW1", "bridge protocol name");
        Require(hello.GetProperty("protocol_version").GetInt32() == 1, "bridge protocol version");
        Require(hello.GetProperty("operations").EnumerateArray().Any(value => value.GetString() == "train"),
            "bridge has a training operation");

        await ExpectAsync<EngineRemoteException>(() => connection.SendAsync("nonexistent_command", cancellationToken: token));
        await connection.SendAsync("hello", new { protocol_version = 1 }, token);
        Console.WriteLine("Live Python bridge handshake and remote error checks passed.");
    }
    catch
    {
        Console.Error.WriteLine(connection.Diagnostics);
        throw;
    }
}
finally
{
    Directory.Delete(temp, recursive: true);
}
