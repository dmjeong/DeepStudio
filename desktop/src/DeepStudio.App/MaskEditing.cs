namespace DeepStudio.App;

internal readonly record struct MaskSpan(int Row, int Left, int Right);
internal sealed record MaskGridSeed(byte ClassId, MaskRect Bounds, IReadOnlyList<MaskSpan> Spans);

internal readonly record struct MaskRect(int X, int Y, int Width, int Height)
{
    internal MaskRect Union(MaskRect other)
    {
        int left = Math.Min(X, other.X);
        int top = Math.Min(Y, other.Y);
        int right = Math.Max(X + Width, other.X + other.Width);
        int bottom = Math.Max(Y + Height, other.Y + other.Height);
        return new(left, top, right - left, bottom - top);
    }
}

internal readonly record struct MaskPoint(double X, double Y);

internal sealed class MaskEditing
{
    private const byte Ignore = 255;

    // Bound prior edits by changed-pixel memory. An individual stroke stays
    // undoable even when that operation alone exceeds the history budget.
    private const int HistoryPixelBudget = 8_000_000;
    private readonly byte[] pixels;
    private readonly byte[] lockedBits;
    private readonly List<Stroke> history = [];
    private int historyCount;
    private long historyPixels;
    private long revisionClock;
    private long revision;
    private long savedRevision;
    private Stroke? active;

    internal MaskEditing(int width, int height, ReadOnlySpan<byte> pixels, ReadOnlySpan<byte> lockedBits = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        if ((long)width * height != pixels.Length)
            throw new ArgumentException("The mask must have one byte per original image pixel.", nameof(pixels));
        if (!lockedBits.IsEmpty && lockedBits.Length != (pixels.Length - 1) / 8 + 1)
            throw new ArgumentException("The lock map must have one bit per original image pixel.", nameof(lockedBits));

        Width = width;
        Height = height;
        this.pixels = pixels.ToArray();
        this.lockedBits = lockedBits.ToArray();
    }

    internal int Width { get; }
    internal int Height { get; }
    internal ReadOnlyMemory<byte> Pixels => pixels;
    internal bool HasActiveStroke => active is not null;
    internal bool CanUndo => active is null && historyCount != 0;
    internal bool CanRedo => active is null && historyCount < history.Count;
    internal bool IsDirty => revision != savedRevision || active?.Changes.Count > 0;
    internal long EditRevision => revision;

    /// <summary>Bounds of pixels changed by the latest editing call, in source coordinates.</summary>
    internal MaskRect? DirtyRegion { get; private set; }

    internal void BeginStroke(int x, int y, int radius, byte classId, bool square = false)
    {
        if (active is not null)
            throw new InvalidOperationException("End or cancel the previous stroke first.");
        ArgumentOutOfRangeException.ThrowIfNegative(radius);
        if ((uint)x >= Width || (uint)y >= Height)
            throw new ArgumentOutOfRangeException(nameof(x), "The stroke must start inside the image.");

        int[] reachByRow = new int[Math.Min(radius, Height - 1) + 1];
        long radiusSquared = (long)radius * radius;
        for (int yOffset = 0; yOffset < reachByRow.Length; yOffset++)
            reachByRow[yOffset] = square ? radius : (int)Math.Sqrt(radiusSquared - (long)yOffset * yOffset);

        active = new Stroke(classId, revision, reachByRow, x, y);
        DirtyRegion = null;
        Stamp(active, x, y, initial: true);
    }

    internal void ContinueStroke(int x, int y)
    {
        DirtyRegion = null;
        if (active is not Stroke stroke)
            return;

        x = Math.Clamp(x, 0, Width - 1);
        y = Math.Clamp(y, 0, Height - 1);
        int px = stroke.LastX;
        int py = stroke.LastY;
        long distanceX = Math.Abs(x - px);
        long distanceY = -Math.Abs(y - py);
        int stepX = px < x ? 1 : -1;
        int stepY = py < y ? 1 : -1;
        long error = distanceX + distanceY;
        while (px != x || py != y)
        {
            long doubled = 2 * error;
            if (doubled >= distanceY)
            {
                error += distanceY;
                px += stepX;
            }
            if (doubled <= distanceX)
            {
                error += distanceX;
                py += stepY;
            }
            Stamp(stroke, px, py, initial: false);
            stroke.LastX = px;
            stroke.LastY = py;
        }
    }

    internal bool FillPolygon(IReadOnlyList<MaskPoint> vertices, byte classId)
    {
        if (active is not null)
            throw new InvalidOperationException("End or cancel the previous stroke first.");
        if (vertices.Count is < 3 or > 4096 || vertices.Any(point =>
                !double.IsFinite(point.X) || !double.IsFinite(point.Y) ||
                point.X < 0 || point.Y < 0 || point.X > Width || point.Y > Height))
            throw new ArgumentException("The polygon needs 3–4096 vertices inside the image.", nameof(vertices));

        active = new Stroke(classId, revision, [], 0, 0);
        DirtyRegion = null;
        var intersections = new double[vertices.Count];
        int firstRow = Math.Clamp((int)Math.Ceiling(vertices.Min(point => point.Y) - .5), 0, Height);
        int afterLastRow = Math.Clamp((int)Math.Ceiling(vertices.Max(point => point.Y) - .5), 0, Height);
        for (int row = firstRow; row < afterLastRow; row++)
        {
            int count = 0;
            double center = row + .5;
            for (int index = 0; index < vertices.Count; index++)
            {
                var a = vertices[index];
                var b = vertices[(index + 1) % vertices.Count];
                if ((a.Y > center) == (b.Y > center))
                    continue;
                intersections[count++] = a.X + (center - a.Y) * (b.X - a.X) / (b.Y - a.Y);
            }
            Array.Sort(intersections, 0, count);
            // Pair crossings in scan order, retaining holes and concave edges.
            for (int index = 0; index + 1 < count; index += 2)
            {
                int left = Math.Clamp((int)Math.Ceiling(intersections[index] - .5), 0, Width);
                int right = Math.Clamp((int)Math.Ceiling(intersections[index + 1] - .5) - 1, -1, Width - 1);
                Paint(active, row, left, right);
            }
        }
        return CommitAreaEdit();
    }

    internal bool FillConnected(int x, int y, byte classId)
    {
        if (active is not null)
            throw new InvalidOperationException("End or cancel the previous stroke first.");
        if ((uint)x >= Width || (uint)y >= Height)
            throw new ArgumentOutOfRangeException(nameof(x), "The fill must start inside the image.");

        DirtyRegion = null;
        int seed = y * Width + x;
        byte original = pixels[seed];
        if (original == classId || IsProtected(seed))
            return false;

        var stroke = active = new Stroke(classId, revision, [], x, y);
        WalkConnected(x, y, index => pixels[index] == original && !IsProtected(index),
            (row, left, right) => Paint(stroke, row, left, right));
        return CommitAreaEdit();
    }

    internal MaskGridSeed? GridSeed(int x, int y)
    {
        if (active is not null || (uint)x >= Width || (uint)y >= Height)
            return null;
        byte original = pixels[y * Width + x];
        if (original is 0 or Ignore)
            return null;

        var visited = new System.Collections.BitArray(pixels.Length);
        var spans = new List<MaskSpan>();
        var bounds = new MaskRect(x, y, 1, 1);
        WalkConnected(x, y, index => pixels[index] == original && !visited[index], (row, left, right) =>
        {
            int first = row * Width;
            for (int column = left; column <= right; column++)
                visited[first + column] = true;
            spans.Add(new(row, left, right));
            bounds = bounds.Union(new(left, row, right - left + 1, 1));
        });
        return new(original, bounds, spans);
    }

    internal bool CanCopyTo(MaskGridSeed seed, GridCopy copy)
    {
        var bounds = seed.Bounds;
        if (copy.X < 0 || copy.Y < 0 || copy.X > Width - bounds.X - bounds.Width || copy.Y > Height - bounds.Y - bounds.Height)
            return false;
        foreach (var span in seed.Spans)
        {
            int start = (span.Row + copy.Y) * Width + copy.X;
            for (int column = span.Left; column <= span.Right; column++)
                if (pixels[start + column] != 0 || IsProtected(start + column))
                    return false;
        }
        return true;
    }

    internal int AddGridCopies(MaskGridSeed seed, IEnumerable<GridCopy> copies)
    {
        if (active is not null)
            throw new InvalidOperationException("End or cancel the previous stroke first.");
        var stroke = active = new Stroke(seed.ClassId, revision, [], 0, 0);
        DirtyRegion = null;
        int added = 0;
        foreach (var copy in copies)
        {
            if (!CanCopyTo(seed, copy))
                continue;
            foreach (var span in seed.Spans)
                Paint(stroke, span.Row + copy.Y, span.Left + copy.X, span.Right + copy.X);
            added++;
        }
        CommitAreaEdit();
        return added;
    }

    internal byte[] BackgroundProposal(ReadOnlySpan<byte> proposal)
    {
        if (proposal.Length != pixels.Length || proposal.IndexOfAnyExcept((byte)0, (byte)255) >= 0)
            throw new ArgumentException("보조 마스크는 원본 크기의 이진 마스크여야 합니다.", nameof(proposal));
        var allowed = new byte[proposal.Length];
        for (int i = 0; i < proposal.Length; i++)
            if (proposal[i] == 255 && pixels[i] == 0 && !IsProtected(i))
                allowed[i] = 255;
        return allowed;
    }

    internal bool ApplyProposal(ReadOnlySpan<byte> proposal, byte classId)
    {
        if (active is not null)
            throw new InvalidOperationException("End or cancel the previous stroke first.");
        if (classId is 0 or Ignore)
            throw new ArgumentOutOfRangeException(nameof(classId));
        var eligible = BackgroundProposal(proposal).AsSpan();
        var stroke = active = new Stroke(classId, revision, [], 0, 0);
        DirtyRegion = null;
        for (int row = 0; row < Height; row++)
        {
            var line = eligible.Slice(row * Width, Width);
            int after = 0;
            while (after < line.Length)
            {
                int start = line[after..].IndexOf((byte)255);
                if (start < 0)
                    break;
                start += after;
                int gap = line[start..].IndexOf((byte)0);
                after = gap < 0 ? Width : start + gap;
                Paint(stroke, row, start, after - 1);
            }
        }
        return CommitAreaEdit();
    }

    private void WalkConnected(int x, int y, Func<int, bool> eligible, Action<int, int, int> visit)
    {
        var pending = new Stack<MaskSpan>();
        FillRun(y, x);
        while (pending.TryPop(out var span))
        {
            if (span.Row > 0)
                VisitRow(span.Row - 1, span.Left, span.Right);
            if (span.Row < Height - 1)
                VisitRow(span.Row + 1, span.Left, span.Right);
        }
        void VisitRow(int row, int left, int right)
        {
            for (int column = left; column <= right; column++)
                if (eligible(row * Width + column))
                    column = FillRun(row, column);
        }

        int FillRun(int row, int column)
        {
            int start = row * Width;
            int left = column, right = column;
            while (left > 0 && eligible(start + left - 1))
                left--;
            while (right < Width - 1 && eligible(start + right + 1))
                right++;
            visit(row, left, right);
            pending.Push(new(row, left, right));
            return right;
        }

    }

    private bool CommitAreaEdit()
    {
        var dirty = DirtyRegion;
        bool result = EndStroke();
        DirtyRegion = dirty;
        return result;
    }

    internal bool EndStroke()
    {
        DirtyRegion = null;
        if (active is not Stroke stroke)
            return false;
        active = null;
        if (stroke.Changes.Count == 0)
            return false;

        for (int i = historyCount; i < history.Count; i++)
            historyPixels -= history[i].Changes.Count;
        history.RemoveRange(historyCount, history.Count - historyCount);
        stroke.ResultRevision = revision = ++revisionClock;
        history.Add(stroke);
        historyCount++;
        historyPixels += stroke.Changes.Count;
        while (history.Count > 1 && historyPixels > HistoryPixelBudget)
        {
            historyPixels -= history[0].Changes.Count;
            history.RemoveAt(0);
            historyCount--;
        }
        return true;
    }

    internal void CancelStroke()
    {
        DirtyRegion = null;
        if (active is not Stroke stroke)
            return;
        active = null;
        RestoreBefore(stroke);
    }

    internal bool Undo()
    {
        DirtyRegion = null;
        if (!CanUndo)
            return false;
        Stroke stroke = history[--historyCount];
        RestoreBefore(stroke);
        revision = stroke.BaseRevision;
        return true;
    }

    internal bool Redo()
    {
        DirtyRegion = null;
        if (!CanRedo)
            return false;
        Stroke stroke = history[historyCount++];
        foreach (var entry in stroke.Changes)
            pixels[entry.Index] = stroke.ClassId;
        DirtyRegion = stroke.Bounds;
        revision = stroke.ResultRevision;
        return true;
    }

    internal void MarkSaved()
    {
        if (active is not null)
            throw new InvalidOperationException("End the stroke before saving the mask.");
        savedRevision = revision;
    }

    internal void RestoreDraft(ReadOnlySpan<byte> snapshot)
    {
        if (IsDirty || active is not null || snapshot.Length != pixels.Length)
            throw new ArgumentException("The draft does not match the current mask.");
        for (int index = 0; index < pixels.Length; index++)
            if (pixels[index] != snapshot[index] && (IsProtected(index) || snapshot[index] == Ignore))
                throw new ArgumentException("The draft would change protected pixels.");
        if (snapshot.SequenceEqual(pixels))
            return;
        snapshot.CopyTo(pixels);
        history.Clear();
        historyCount = 0;
        historyPixels = 0;
        revision = ++revisionClock;
        DirtyRegion = new(0, 0, Width, Height);
    }

    private void RestoreBefore(Stroke stroke)
    {
        foreach (var entry in stroke.Changes)
            pixels[entry.Index] = entry.Previous;
        DirtyRegion = stroke.Bounds;
    }

    private void Stamp(Stroke stroke, int x, int y, bool initial)
    {
        int verticalReach = stroke.ReachByRow.Length - 1;
        int firstRow = Math.Max(0, y - verticalReach);
        int lastRow = (int)Math.Min(Height - 1, (long)y + verticalReach);
        for (int row = firstRow; row <= lastRow; row++)
        {
            int reach = stroke.ReachByRow[Math.Abs(row - y)];
            int left = Math.Max(0, x - reach);
            int right = (int)Math.Min(Width - 1, (long)x + reach);
            int previousRow = Math.Abs(row - stroke.LastY);
            if (initial || previousRow > verticalReach)
            {
                Paint(stroke, row, left, right);
                continue;
            }

            // Adjacent Bresenham centers overlap. Paint only new spans on
            // each row, so a wide brush does not rewrite its whole circle.
            int previousReach = stroke.ReachByRow[previousRow];
            int previousLeft = Math.Max(0, stroke.LastX - previousReach);
            int previousRight = (int)Math.Min(Width - 1, (long)stroke.LastX + previousReach);
            Paint(stroke, row, left, Math.Min(right, previousLeft - 1));
            Paint(stroke, row, Math.Max(left, previousRight + 1), right);
        }
    }

    private void Paint(Stroke stroke, int row, int left, int right)
    {
        int first = -1;
        int last = -1;
        for (int x = left; x <= right; x++)
        {
            int index = row * Width + x;
            byte previous = pixels[index];
            if (previous == stroke.ClassId || IsProtected(index))
                continue;
            stroke.Changes.Add(new(index, previous));
            pixels[index] = stroke.ClassId;
            if (first == -1)
                first = x;
            last = x;
        }

        if (first != -1)
        {
            var changed = new MaskRect(first, row, last - first + 1, 1);
            DirtyRegion = DirtyRegion?.Union(changed) ?? changed;
            stroke.Bounds = stroke.Bounds?.Union(changed) ?? changed;
        }
    }

    private bool IsProtected(int index) => pixels[index] == Ignore ||
        (lockedBits.Length != 0 && (lockedBits[index >> 3] & (1 << (index & 7))) != 0);

    private readonly record struct PixelChange(int Index, byte Previous);

    private sealed class Stroke(byte classId, long baseRevision, int[] reachByRow, int x, int y)
    {
        internal byte ClassId { get; } = classId;
        internal long BaseRevision { get; } = baseRevision;
        internal long ResultRevision { get; set; }
        internal int[] ReachByRow { get; } = reachByRow;
        internal int LastX { get; set; } = x;
        internal int LastY { get; set; } = y;
        internal List<PixelChange> Changes { get; } = [];
        internal MaskRect? Bounds { get; set; }
    }
}
