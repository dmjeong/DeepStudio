using DeepStudio.App;
using static TransportChecks;

internal static class PreviewCacheChecks
{
    internal static async Task RunAsync()
    {
        var cache = new SelectionPreviewCache<int, string>();
        static Task<string> Unexpected() => throw new InvalidOperationException("unexpected preview read");
        var a = new TaskCompletionSource<string>();
        var warm = cache.GetAsync(1, () => true, () => a.Task);
        var obsolete = true;
        var skipped = cache.GetAsync(2, () => obsolete, Unexpected);
        var same = cache.GetAsync(1, () => true, Unexpected);
        obsolete = false;
        a.SetResult("one");
        Require(await warm == "one" && await skipped is null && await same == "one",
            "skip stale selection and reuse outstanding neighbor read");
        var b = new TaskCompletionSource<string>();
        var old = cache.GetAsync(3, () => true, () => b.Task);
        Require(cache.GetAsync(1, () => true, Unexpected).IsCompletedSuccessfully, "cached click bypasses busy reader");
        cache.Clear();
        b.SetResult("other project");
        Require(await old is null, "project change invalidates in-flight read");
        for (int i = 0; i < 4; i++)
            Require(await cache.GetAsync(i, () => true, () => Task.FromResult(i.ToString())) == i.ToString(), "cache loads a new row");
        Require(await cache.GetAsync(0, () => true, () => Task.FromResult("evicted")) == "evicted", "three-entry cap");
        await ExpectAsync<IOException>(() => cache.GetAsync(4, () => true, () => Task.FromException<string>(new IOException())));
        Require(await cache.GetAsync(4, () => true, () => Task.FromResult("retry")) == "retry", "do not cache failures");
        Console.WriteLine("Preview row selection, stale read, project switch, eviction and retry checks passed.");
    }
}
