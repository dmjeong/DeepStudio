namespace DeepStudio.App;

internal readonly record struct MaskRegion(byte ClassId, int First, int VisiblePoint, int Area, MaskRect Bounds, bool Locked);
internal readonly record struct MaskSpan(int Row, int Left, int Right);
internal sealed record MaskGridSeed(byte ClassId, MaskRect Bounds, IReadOnlyList<MaskSpan> Spans);
internal sealed record MaskGridPlacement(AnchoredGridCell Cell, IReadOnlyList<MaskSpan> Spans);

internal sealed class MaskGridFootprint
{
    private readonly MaskRect bounds;
    private readonly System.Collections.BitArray foreground;

    internal MaskGridFootprint(MaskGridSeed seed)
    {
        bounds = seed.Bounds;
        foreground = new(bounds.Width * bounds.Height);
        foreach (var span in seed.Spans)
        {
            int start = (span.Row - bounds.Y) * bounds.Width - bounds.X;
            for (int x = span.Left; x <= span.Right; x++)
                foreground[start + x] = true;
        }
    }

    internal GridPoint Center => new(bounds.X + bounds.Width / 2.0, bounds.Y + bounds.Height / 2.0);
    internal GridPoint[] Corners(AnchoredGridCell cell) => cell.Corners(Center, bounds.Width, bounds.Height);

    internal bool Contains(int x, int y)
    {
        int column = x - bounds.X, row = y - bounds.Y;
        return (uint)column < bounds.Width && (uint)row < bounds.Height && foreground[row * bounds.Width + column];
    }

    internal MaskGridPlacement? Place(AnchoredGridCell cell, int width, int height, Func<int, int, bool>? allowed = null)
    {
        var corners = Corners(cell);
        if (!AnchoredGrid.Inside(corners, width, height))
            return null;

        int top = Math.Clamp((int)Math.Floor(corners.Min(p => p.Y)), 0, height);
        int bottom = Math.Clamp((int)Math.Ceiling(corners.Max(p => p.Y)), 0, height);
        int left = Math.Clamp((int)Math.Floor(corners.Min(p => p.X)), 0, width);
        int right = Math.Clamp((int)Math.Ceiling(corners.Max(p => p.X)), 0, width);
        var spans = new List<MaskSpan>();
        for (int y = top; y < bottom; y++)
        {
            int start = -1;
            for (int x = left; x < right; x++)
            {
                var source = cell.InverseMap(new(x + .5, y + .5), Center);
                if (Contains((int)Math.Floor(source.X), (int)Math.Floor(source.Y)))
                {
                    if (allowed is not null && !allowed(x, y))
                        return null;
                    if (start < 0) start = x;
                }
                else if (start >= 0)
                {
                    spans.Add(new(y, start, x - 1));
                    start = -1;
                }
            }
            if (start >= 0)
                spans.Add(new(y, start, right - 1));
        }
        return spans.Count > 0 ? new(cell, spans) : null;
    }
}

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

    internal void BeginStroke(int x, int y, int radius, byte classId, bool square = false,
        byte? existingClass = null, MaskGridFootprint? region = null)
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

        active = new Stroke(classId, revision, reachByRow, x, y)
        {
            ExistingClass = existingClass,
            Region = region,
        };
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

    internal bool FillRectangle(int x0, int y0, int x1, int y1, byte classId)
    {
        if (active is not null || classId is 0 or Ignore || (uint)x0 >= Width || (uint)y0 >= Height)
            return false;
        x1 = Math.Clamp(x1, 0, Width - 1);
        y1 = Math.Clamp(y1, 0, Height - 1);
        DirtyRegion = null;
        var stroke = active = new Stroke(classId, revision, [], x0, y0) { ExistingClass = 0 };
        for (int y = Math.Min(y0, y1); y <= Math.Max(y0, y1); y++)
            Paint(stroke, y, Math.Min(x0, x1), Math.Max(x0, x1));
        return CommitAreaEdit();
    }

    internal MaskSpan? Duplicate(MaskGridSeed seed)
    {
        if (active is not null || seed.Spans.Count == 0 || !CanReplaceSeed(seed)) return null;
        int w = seed.Bounds.Width + 1, h = seed.Bounds.Height + 1;
        foreach (var (dx, dy) in new[] { (w, 0), (0, h), (-w, 0), (0, -h), (w, h), (-w, h), (-w, -h), (w, -h) })
        {
            var copy = new GridCopy(1, 1, dx, dy);
            if (!CanCopyTo(seed, copy)) continue;
            // Do not merge a new component into a different same-class object.
            if (seed.Spans.Any(span => TouchesClass(span, dx, dy))) continue;
            if (AddGridCopies(seed, [copy]) == 1)
            {
                var first = seed.Spans[0];
                return new(first.Row + dy, first.Left + dx, first.Right + dx);
            }
        }
        return null;

        bool TouchesClass(MaskSpan span, int dx, int dy)
        {
            int row = span.Row + dy, left = span.Left + dx, right = span.Right + dx;
            if (left > 0 && pixels[row * Width + left - 1] == seed.ClassId ||
                right + 1 < Width && pixels[row * Width + right + 1] == seed.ClassId) return true;
            int count = right - left + 1;
            return row > 0 && pixels.AsSpan((row - 1) * Width + left, count).Contains(seed.ClassId) ||
                   row + 1 < Height && pixels.AsSpan((row + 1) * Width + left, count).Contains(seed.ClassId);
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
        if (copy.X < -bounds.X || copy.Y < -bounds.Y || copy.X > Width - bounds.X - bounds.Width || copy.Y > Height - bounds.Y - bounds.Height)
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

    internal bool CanReplaceSeed(MaskGridSeed seed)
    {
        foreach (var span in seed.Spans)
        for (int x = span.Left; x <= span.Right; x++)
        {
            int index = span.Row * Width + x;
            if (pixels[index] != seed.ClassId || IsProtected(index))
                return false;
        }
        return true;
    }

    internal bool CanPlaceGridMask(MaskGridPlacement candidate, MaskGridFootprint? replaced = null)
    {
        foreach (var span in candidate.Spans)
        for (int x = span.Left; x <= span.Right; x++)
        {
            if (!CanPaintGridPixel(x, span.Row, replaced))
                return false;
        }
        return true;
    }

    internal MaskGridPlacement? DescribeGridMask(AnchoredGridCell cell, MaskGridFootprint footprint, bool replaceSeed) =>
        footprint.Place(cell, Width, Height, (x, y) => CanPaintGridPixel(x, y, replaceSeed ? footprint : null));

    private bool CanPaintGridPixel(int x, int y, MaskGridFootprint? replaced)
    {
        int index = y * Width + x;
        return !IsProtected(index) && (pixels[index] == 0 || replaced?.Contains(x, y) == true);
    }

    internal bool ReclassifyComponent(MaskGridSeed seed, byte classId)
    {
        if (active is not null || seed.ClassId == classId || !CanReplaceSeed(seed))
            return false;
        DirtyRegion = null;
        var stroke = active = new Stroke(classId, revision, [], 0, 0);
        foreach (var span in seed.Spans)
            Paint(stroke, span.Row, span.Left, span.Right);
        return CommitAreaEdit();
    }

    internal MaskPoint SnapToBoundary(MaskPoint point, double radius)
    {
        int top = Math.Max(0, (int)Math.Floor(point.Y - radius));
        int bottom = Math.Min(Height - 1, (int)Math.Floor(point.Y + radius));
        int left = Math.Max(0, (int)Math.Floor(point.X - radius));
        int right = Math.Min(Width - 1, (int)Math.Floor(point.X + radius));
        double best = radius * radius;
        var nearest = point;
        for (int y = top; y <= bottom; y++)
        for (int x = left; x <= right; x++)
        {
            int index = y * Width + x;
            byte id = pixels[index];
            if (id is 0 or Ignore)
                continue;
            double onRow = Math.Clamp(point.Y, y, y + 1.0);
            double onColumn = Math.Clamp(point.X, x, x + 1.0);
            if (x == 0 || pixels[index - 1] != id) Consider(x, onRow);
            if (x == Width - 1 || pixels[index + 1] != id) Consider(x + 1.0, onRow);
            if (y == 0 || pixels[index - Width] != id) Consider(onColumn, y);
            if (y == Height - 1 || pixels[index + Width] != id) Consider(onColumn, y + 1.0);
        }
        return nearest;

        void Consider(double x, double y)
        {
            double dx = x - point.X, dy = y - point.Y;
            double distance = dx * dx + dy * dy;
            if (distance < best)
            {
                best = distance;
                nearest = new(x, y);
            }
        }
    }

    internal int ApplyGrid(MaskGridSeed seed, MaskGridFootprint footprint, byte classId, bool replaceSeed,
        IEnumerable<MaskGridPlacement> candidates)
    {
        if (active is not null)
            throw new InvalidOperationException("End or cancel the previous stroke first.");
        var stroke = active = new Stroke(classId, revision, [], 0, 0);
        DirtyRegion = null;
        int added = 0;
        foreach (var candidate in candidates.OrderBy(item => item.Cell.Row).ThenBy(item => item.Cell.Column))
        {
            bool replacing = replaceSeed && candidate.Cell.IsSeed && CanReplaceSeed(seed);
            if ((candidate.Cell.IsSeed && !replacing) || !CanPlaceGridMask(candidate, replacing ? footprint : null))
                continue;
            if (replacing)
                foreach (var span in seed.Spans)
                    Paint(stroke, span.Row, span.Left, span.Right, 0);
            foreach (var span in candidate.Spans)
                Paint(stroke, span.Row, span.Left, span.Right);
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

    // Work on an owned snapshot. Clearing each visited span avoids allocating a
    // full-size visited map per object and uses the same connectivity as the editor.
    internal List<MaskRegion> ListRegions(byte[] snapshot, byte[] hiddenBits, byte[]? baseline, CancellationToken token)
    {
        if (snapshot.Length != pixels.Length || ReferenceEquals(snapshot, pixels) ||
            (baseline is not null && (baseline.Length != pixels.Length || hiddenBits.Length != (pixels.Length + 7) / 8)))
            throw new ArgumentException("Invalid label snapshot.");
        var result = new List<MaskRegion>();
        for (int index = 0; index < snapshot.Length; index++)
        {
            token.ThrowIfCancellationRequested();
            int next = snapshot.AsSpan(index).IndexOfAnyExcept((byte)0, Ignore);
            if (next < 0) break;
            index += next;
            byte id = snapshot[index];
            int area = 0, visible = -1;
            bool locked = false;
            var bounds = new MaskRect(index % Width, index / Width, 1, 1);
            WalkConnected(bounds.X, bounds.Y, i => snapshot[i] == id, (y, left, right) =>
            {
                token.ThrowIfCancellationRequested();
                int start = y * Width + left, length = right - left + 1;
                bounds = bounds.Union(new(left, y, length, 1));
                area += length;
                for (int i = start; i < start + length; i++)
                {
                    if (visible < 0 && (baseline is null || baseline[i] != id || (hiddenBits[i >> 3] & (1 << (i & 7))) == 0))
                        visible = i;
                    if (!locked && lockedBits.Length > 0 && (lockedBits[i >> 3] & (1 << (i & 7))) != 0) locked = true;
                    snapshot[i] = 0;
                }
            });
            result.Add(new(id, index, visible, area, bounds, locked));
        }
        return result;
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
            pixels[entry.Index] = entry.Value;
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
        for (int offset = stroke.Changes.Count - 1; offset >= 0; offset--)
        {
            var entry = stroke.Changes[offset];
            pixels[entry.Index] = entry.Previous;
        }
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

    private void Paint(Stroke stroke, int row, int left, int right, byte? overrideClass = null)
    {
        byte value = overrideClass ?? stroke.ClassId;
        int first = -1;
        int last = -1;
        for (int x = left; x <= right; x++)
        {
            int index = row * Width + x;
            byte previous = pixels[index];
            if (previous == value || IsProtected(index) ||
                (stroke.ExistingClass is byte existing && previous != existing) ||
                (stroke.Region is { } region && !region.Contains(x, row)))
                continue;
            stroke.Changes.Add(new(index, previous, value));
            pixels[index] = value;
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

    private readonly record struct PixelChange(int Index, byte Previous, byte Value);

    private sealed class Stroke(byte classId, long baseRevision, int[] reachByRow, int x, int y)
    {
        internal byte ClassId { get; } = classId;
        internal long BaseRevision { get; } = baseRevision;
        internal long ResultRevision { get; set; }
        internal int[] ReachByRow { get; } = reachByRow;
        internal int LastX { get; set; } = x;
        internal int LastY { get; set; } = y;
        internal byte? ExistingClass { get; init; }
        internal MaskGridFootprint? Region { get; init; }
        internal List<PixelChange> Changes { get; } = [];
        internal MaskRect? Bounds { get; set; }
    }
}
