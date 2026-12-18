using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace DeepStudio.EngineClient;

public sealed class EngineConnection : IAsyncDisposable
{
    private const int DiagnosticLimit = 16384;
    private readonly Process process;
    private readonly Stream input;
    private readonly Stream output;
    private readonly TimeSpan requestTimeout;
    private readonly SemaphoreSlim commandLock = new(1, 1);
    private readonly CancellationTokenSource shutdown = new();
    private readonly StringBuilder diagnostics = new();
    private readonly Task diagnosticsTask;
    private readonly object disposalLock = new();
    private Task? disposal;
    private int broken;

    private EngineConnection(Process process, TimeSpan requestTimeout)
    {
        this.process = process;
        this.requestTimeout = requestTimeout;
        input = process.StandardInput.BaseStream;
        output = process.StandardOutput.BaseStream;
        diagnosticsTask = ReadDiagnosticsAsync(process.StandardError);
    }

    public string Diagnostics
    {
        get
        {
            lock (diagnostics)
                return diagnostics.ToString();
        }
    }

    public static EngineConnection Start(
        string pythonExecutable, string engineRoot, string? stateDirectory = null, TimeSpan? requestTimeout = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(pythonExecutable);
        ArgumentException.ThrowIfNullOrWhiteSpace(engineRoot);
        var deadline = requestTimeout ?? TimeSpan.FromSeconds(30);
        if (deadline <= TimeSpan.Zero || deadline.TotalMilliseconds > uint.MaxValue - 1)
            throw new ArgumentOutOfRangeException(nameof(requestTimeout));

        string root = Path.GetFullPath(engineRoot);
        string executable = Path.GetFullPath(pythonExecutable);
        if (!File.Exists(executable))
            throw new FileNotFoundException("The configured Python executable was not found.", executable);
        if (!Directory.Exists(Path.Combine(root, "python", "studio_bridge")))
            throw new DirectoryNotFoundException("The Python bridge was not found under " + root);

        var noBom = new UTF8Encoding(false);
        var info = new ProcessStartInfo
        {
            FileName = executable,
            WorkingDirectory = root,
            CreateNoWindow = true,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardInputEncoding = noBom,
            StandardErrorEncoding = noBom,
        };
        info.ArgumentList.Add("-u");
        info.ArgumentList.Add("-m");
        info.ArgumentList.Add("studio_bridge");
        if (stateDirectory is not null)
        {
            info.ArgumentList.Add("--state-dir");
            info.ArgumentList.Add(Path.GetFullPath(stateDirectory));
        }
        info.Environment.Remove("PYTHONHOME");
        info.Environment["PYTHONPATH"] = Path.Combine(root, "python");
        info.Environment["PYTHONUTF8"] = "1";
        info.Environment["PYTHONIOENCODING"] = "utf-8";
        info.Environment["PYTHONDONTWRITEBYTECODE"] = "1";
        Process started = Process.Start(info) ?? throw new IOException("Could not start the Python bridge.");
        try
        {
            return new EngineConnection(started, deadline);
        }
        catch
        {
            Stop(started);
            started.Dispose();
            throw;
        }
    }

    public async Task<EngineReply> SendAsync(
        string command, object? payload = null, CancellationToken cancellationToken = default, string? requestId = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(command);
        string id = requestId ?? Guid.NewGuid().ToString("N");
        ArgumentException.ThrowIfNullOrWhiteSpace(id);
        ObjectDisposedException.ThrowIf(shutdown.IsCancellationRequested, this);
        if (Volatile.Read(ref broken) != 0)
            throw new IOException("The Python bridge disconnected. " + Diagnostics);

        cancellationToken.ThrowIfCancellationRequested();
        byte[] header = JsonSerializer.SerializeToUtf8Bytes(new { type = command, request_id = id });
        byte[] body = payload is null ? [] : JsonSerializer.SerializeToUtf8Bytes(payload);
        if (header.Length > DvwFrame.MaxHeaderSize || body.Length > DvwFrame.MaxPayloadSize)
            throw new ArgumentException("Request exceeds the DVW1 frame limits.");

        // A cancelled caller can stop waiting immediately. If the frame is already
        // on the wire, finish reading that reply before the next request begins.
        Task<EngineReply> operation = ExchangeAsync(id, header, body, cancellationToken);
        try
        {
            return await operation.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            _ = ObserveAsync(operation);
            throw;
        }
    }

    private async Task<EngineReply> ExchangeAsync(string id, byte[] header, byte[] body, CancellationToken caller)
    {
        using var queueCancellation = CancellationTokenSource.CreateLinkedTokenSource(caller, shutdown.Token);
        await commandLock.WaitAsync(queueCancellation.Token).ConfigureAwait(false);
        try
        {
            queueCancellation.Token.ThrowIfCancellationRequested();
            if (Volatile.Read(ref broken) != 0)
                throw new IOException("The Python bridge disconnected. " + Diagnostics);

            using var transportCancellation = CancellationTokenSource.CreateLinkedTokenSource(shutdown.Token);
            Task<EngineReply> wire = ExchangeFrameAsync(id, header, body, transportCancellation.Token);
            try
            {
                return await wire.WaitAsync(requestTimeout, shutdown.Token).ConfigureAwait(false);
            }
            catch (EngineRemoteException)
            {
                throw;
            }
            catch (Exception error)
            {
                transportCancellation.Cancel();
                _ = ObserveAsync(wire);
                Interlocked.Exchange(ref broken, 1);
                if (!shutdown.IsCancellationRequested)
                {
                    Stop(process);
                    if (error is IOException)
                    {
                        try { await diagnosticsTask.WaitAsync(TimeSpan.FromSeconds(2)).ConfigureAwait(false); }
                        catch (TimeoutException) { }
                    }
                }
                throw;
            }
        }
        finally
        {
            commandLock.Release();
        }
    }

    private async Task<EngineReply> ExchangeFrameAsync(string id, byte[] header, byte[] body, CancellationToken token)
    {
        await DvwFrame.WriteAsync(input, header, body, token).ConfigureAwait(false);
        EngineReply reply = await DvwFrame.ReadAsync(output, token).ConfigureAwait(false);
        if (DvwFrame.ReadString(reply.Header, "request_id") != id)
            throw new InvalidDataException("The DVW1 reply did not match its request ID.");

        string? type = DvwFrame.ReadString(reply.Header, "type");
        string? status = DvwFrame.ReadString(reply.Header, "status");
        if (type == "error" && status == "error")
            throw new EngineRemoteException(
                DvwFrame.ReadString(reply.Header, "code") ?? "engine_error",
                DvwFrame.ReadString(reply.Header, "message") ?? "The Python bridge rejected the request.");
        if (type != "response" || status != "ok")
            throw new InvalidDataException("Invalid DVW1 reply type or status.");
        return reply;
    }

    private async Task ReadDiagnosticsAsync(StreamReader stderr)
    {
        var buffer = new char[4096];
        try
        {
            while (await stderr.ReadAsync(buffer.AsMemory()).ConfigureAwait(false) is int count && count != 0)
            {
                lock (diagnostics)
                {
                    diagnostics.Append(buffer, 0, count);
                    if (diagnostics.Length > DiagnosticLimit)
                        diagnostics.Remove(0, diagnostics.Length - DiagnosticLimit);
                }
            }
        }
        catch (Exception error) when (error is IOException or ObjectDisposedException)
        {
            // A forced engine exit can close stderr while the last read is pending.
        }
    }

    public ValueTask DisposeAsync()
    {
        lock (disposalLock)
            return new ValueTask(disposal ??= DisposeCoreAsync());
    }

    private async Task DisposeCoreAsync()
    {
        shutdown.Cancel();
        try
        {
            input.Dispose();
            await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(35)).ConfigureAwait(false);
        }
        catch (Exception error) when (error is TimeoutException or IOException)
        {
            Stop(process);
        }
        finally
        {
            process.Dispose();
        }
        try
        {
            await diagnosticsTask.WaitAsync(TimeSpan.FromSeconds(2)).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            // Descendants might still own the redirected handle during a forced exit.
        }
    }

    private static async Task ObserveAsync(Task task)
    {
        try { await task.ConfigureAwait(false); }
        catch (Exception) { } // The original wait was cancelled or timed out.
    }

    private static void Stop(Process process)
    {
        try
        {
            if (!process.HasExited)
                process.Kill(entireProcessTree: true);
        }
        catch (Exception error) when (error is InvalidOperationException or System.ComponentModel.Win32Exception)
        {
            // A concurrent exit may make the process handle unusable.
        }
    }
}
