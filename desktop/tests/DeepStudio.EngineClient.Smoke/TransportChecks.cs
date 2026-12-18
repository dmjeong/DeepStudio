using DeepStudio.EngineClient;

internal static class TransportChecks
{
    private const string Stub = """
        import json, pathlib, struct, sys, time

        root = pathlib.Path(sys.argv[2])
        root.mkdir(exist_ok=True)
        stream = sys.stdin.buffer
        out = sys.stdout.buffer

        def publish(header, data):
            header = json.dumps(header, ensure_ascii=False).encode("utf-8")
            data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            message = struct.pack("<4sIQ", b"DVW1", len(header), len(data)) + header + data
            for x in range(0, len(message), 3):
                out.write(message[x:x+3])
                out.flush()

        try:
            while prefix := stream.read(16):
                magic, length, body = struct.unpack("<4sIQ", prefix)
                assert magic == b"DVW1"
                request = json.loads(stream.read(length))
                payload = json.loads(stream.read(body)) if body else None
                command = request["type"]
                header = {"type":"response", "status":"ok", "request_id":request["request_id"]}
                if command == "stall":
                    time.sleep(60)
                elif command == "startup_error":
                    sys.stderr.write("실행 시작 오류\n")
                    sys.stderr.flush()
                    break
                elif command == "truncated":
                    out.write(b"DVW1")
                    out.flush()
                    break
                elif command == "oversized":
                    out.write(struct.pack("<4sIQ", b"DVW1", 65537, 0))
                    out.flush()
                    break
                elif command == "wrong_id":
                    header["request_id"] = "wrong"
                elif command == "error":
                    header.update(type="error", status="error", code="test_error", message="테스트")
                elif command == "slow":
                    (root / "started").touch()
                    while not (root / "continue").is_file():
                        time.sleep(.01)
                else:
                    sys.stderr.write("x" * 200000 + "진단!")
                    sys.stderr.flush()
                publish(header, {"command": command, "body": payload})
        finally:
            (root / "closed").touch()
        """;

    internal static async Task RunAsync(string python, string temp, CancellationToken token)
    {
        string root = Path.Combine(temp, "전송 테스트");
        string package = Path.Combine(root, "python", "studio_bridge");
        Directory.CreateDirectory(package);
        await File.WriteAllTextAsync(Path.Combine(package, "__main__.py"), Stub, token);

        string healthy = Path.Combine(root, "health");
        await using (var connection = EngineConnection.Start(python, root, healthy))
        {
            var reply = await connection.SendAsync("echo", new { text = "검사 이미지" }, token, "request1");
            Require(reply.Header.GetProperty("request_id").GetString() == "request1", "reply id");
            Require(reply.Payload!.Value.GetProperty("body").GetProperty("text").GetString() == "검사 이미지", "UTF-8");
            await EventuallyAsync(() => connection.Diagnostics.EndsWith("진단!"), token);
            Require(connection.Diagnostics.Length <= 16384, "stderr must be bounded");

            var remoteError = await ExpectAsync<EngineRemoteException>(() => connection.SendAsync("error", cancellationToken: token));
            Require(remoteError.Code == "test_error" && remoteError.Message == "테스트", "remote error");

            using var abandoned = CancellationTokenSource.CreateLinkedTokenSource(token);
            var slow = connection.SendAsync("slow", cancellationToken: abandoned.Token);
            await EventuallyAsync(() => File.Exists(Path.Combine(healthy, "started")), token);
            abandoned.Cancel();
            await ExpectAsync<OperationCanceledException>(() => slow.WaitAsync(TimeSpan.FromSeconds(5), token));
            File.WriteAllText(Path.Combine(healthy, "continue"), "");
            Require((await connection.SendAsync("echo", cancellationToken: token)).Payload!.Value.GetProperty("command").GetString() == "echo",
                "an abandoned response must not corrupt the next request");
        }
        Require(File.Exists(Path.Combine(healthy, "closed")), "disposing must close stdin cleanly");

        await VerifyFailureAsync<EndOfStreamException>("truncated");
        await using (var failed = EngineConnection.Start(python, root, Path.Combine(root, "startup_error")))
        {
            await ExpectAsync<EndOfStreamException>(() => failed.SendAsync("startup_error", cancellationToken: token));
            Require(failed.Diagnostics.Contains("실행 시작 오류"), "bridge exit diagnostics must be available with the transport failure");
        }
        await VerifyFailureAsync<InvalidDataException>("oversized");
        await VerifyFailureAsync<InvalidDataException>("wrong_id");
        await VerifyFailureAsync<TimeoutException>("stall", TimeSpan.FromSeconds(2));

        async Task VerifyFailureAsync<T>(string command, TimeSpan? timeout = null) where T : Exception
        {
            await using var connection = EngineConnection.Start(python, root, Path.Combine(root, command), timeout);
            await ExpectAsync<T>(() => connection.SendAsync(command, cancellationToken: token));
            await ExpectAsync<IOException>(() => connection.SendAsync("echo", cancellationToken: token));
        }
    }

    internal static async Task EventuallyAsync(Func<bool> condition, CancellationToken token)
    {
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(token);
        deadline.CancelAfter(TimeSpan.FromSeconds(15));
        while (!condition())
            await Task.Delay(20, deadline.Token);
    }

    internal static void Require(bool valid, string description)
    {
        if (!valid)
            throw new InvalidOperationException("Failed check: " + description);
    }

    internal static async Task<T> ExpectAsync<T>(Func<Task> operation) where T : Exception
    {
        try
        {
            await operation();
        }
        catch (T error)
        {
            return error;
        }
        throw new InvalidOperationException("Expected " + typeof(T).Name);
    }
}
