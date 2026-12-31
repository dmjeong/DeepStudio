namespace DeepStudio.App;

/// <summary>
/// Owned by the UI dispatcher. Keep only the previous, current and nearby preview.
/// One in-flight read per pane lets a click reuse an ongoing prefetch. Obsolete
/// selections drop out before touching the filesystem or the serial Python bridge.
/// </summary>
internal sealed class SelectionPreviewCache<TKey, TValue> where TKey : notnull where TValue : class
{
    private readonly List<(TKey Key, TValue Value)> entries = [];
    private readonly SemaphoreSlim reader = new(1, 1);
    private int generation;

    internal void Clear()
    {
        generation++;
        entries.Clear();
    }

    private TValue? Find(TKey key)
    {
        int i = entries.FindIndex(entry => EqualityComparer<TKey>.Default.Equals(entry.Key, key));
        if (i < 0) return null;
        var entry = entries[i];
        entries.RemoveAt(i);
        entries.Add(entry);
        return entry.Value;
    }

    internal async Task<TValue?> GetAsync(TKey key, Func<bool> wanted, Func<Task<TValue>> read)
    {
        if (!wanted()) return null;
        if (Find(key) is { } hit) return hit;
        int start = generation;
        await reader.WaitAsync();
        try
        {
            if (generation != start || !wanted()) return null;
            if (Find(key) is { } ready) return ready;
            var value = await read();
            if (generation != start) return null;
            if (entries.Count == 3) entries.RemoveAt(0);
            entries.Add((key, value));
            return wanted() ? value : null;
        }
        finally { reader.Release(); }
    }
}
