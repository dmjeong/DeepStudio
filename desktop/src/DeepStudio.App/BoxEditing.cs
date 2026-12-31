using System.Collections.Immutable;

namespace DeepStudio.App;

internal readonly record struct BoxPoint(double X, double Y)
{
    internal BoxPoint Clamp() => new(Math.Clamp(X, 0, 1), Math.Clamp(Y, 0, 1));
}

internal sealed record BoxLabel(int ClassId, ImmutableArray<double> Coordinates)
{
    internal bool Rotated => Coordinates.Length == 8;

    // Deserializing a draft allocates new coordinate arrays even for unchanged boxes.
    public bool Equals(BoxLabel? other) => ReferenceEquals(this, other) || other is not null &&
        ClassId == other.ClassId && Coordinates.AsSpan().SequenceEqual(other.Coordinates.AsSpan());

    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(ClassId);
        foreach (double value in Coordinates)
            hash.Add(value);
        return hash.ToHashCode();
    }

    internal bool SameGridPosition(BoxLabel other)
    {
        if (ClassId != other.ClassId || Coordinates.Length != other.Coordinates.Length)
            return false;
        for (int i = 0; i < Coordinates.Length; i++)
            if (Math.Abs(Coordinates[i] - other.Coordinates[i]) >= 1e-9)
                return false;
        return true;
    }

    internal ImmutableArray<BoxPoint> Corners
    {
        get
        {
            if (Rotated)
                return [new(Coordinates[0], Coordinates[1]), new(Coordinates[2], Coordinates[3]),
                    new(Coordinates[4], Coordinates[5]), new(Coordinates[6], Coordinates[7])];

            var left = Coordinates[0] - Coordinates[2] / 2;
            var top = Coordinates[1] - Coordinates[3] / 2;
            var right = Coordinates[0] + Coordinates[2] / 2;
            var bottom = Coordinates[1] + Coordinates[3] / 2;
            return [new(left, top), new(right, top), new(right, bottom), new(left, bottom)];
        }
    }

    internal static BoxLabel Rectangle(int classId, BoxPoint start, BoxPoint end)
    {
        start = start.Clamp();
        end = end.Clamp();
        return new(classId,
            [(start.X + end.X) / 2, (start.Y + end.Y) / 2, Math.Abs(start.X - end.X), Math.Abs(start.Y - end.Y)]);
    }

    internal static BoxLabel? Oriented(int classId, BoxPoint first, BoxPoint second, BoxPoint third,
        double width, double height)
    {
        var dx = (second.X - first.X) * width;
        var dy = (second.Y - first.Y) * height;
        var length = Math.Sqrt(dx * dx + dy * dy);
        if (length < 2)
            return null;
        var nx = -dy / length;
        var ny = dx / length;
        var depth = (third.X - first.X) * width * nx + (third.Y - first.Y) * height * ny;
        if (Math.Abs(depth) < 2)
            return null;

        var offsetX = depth * nx / width;
        var offsetY = depth * ny / height;
        var x2 = second.X + offsetX;
        var y2 = second.Y + offsetY;
        var x3 = first.X + offsetX;
        var y3 = first.Y + offsetY;
        const double epsilon = 1e-12;
        if (new[] { x2, y2, x3, y3 }.Any(value => value < -epsilon || value > 1 + epsilon))
            return null;
        return new(classId, [first.X, first.Y, second.X, second.Y,
            Math.Clamp(x2, 0, 1), Math.Clamp(y2, 0, 1), Math.Clamp(x3, 0, 1), Math.Clamp(y3, 0, 1)]);
    }

    internal BoxLabel Moved(BoxPoint from, BoxPoint to)
    {
        var corners = Corners;
        var dx = Math.Clamp(to.X - from.X, -corners.Min(v => v.X), 1 - corners.Max(v => v.X));
        var dy = Math.Clamp(to.Y - from.Y, -corners.Min(v => v.Y), 1 - corners.Max(v => v.Y));
        if (dx == 0 && dy == 0)
            return this;
        return Rotated
            ? new(ClassId, [.. Coordinates.Select((value, i) => Math.Clamp(value + (i % 2 == 0 ? dx : dy), 0, 1))])
            : new(ClassId, [Coordinates[0] + dx, Coordinates[1] + dy, Coordinates[2], Coordinates[3]]);
    }

    internal BoxLabel? GridCopy(int x, int y, int width, int height)
    {
        double dx = (double)x / width;
        double dy = (double)y / height;
        if (Corners.Any(point => point.X + dx is < 0 or > 1 || point.Y + dy is < 0 or > 1))
            return null;
        return Rotated
            ? new(ClassId, [.. Coordinates.Select((value, index) => value + (index % 2 == 0 ? dx : dy))])
            : new(ClassId, [Coordinates[0] + dx, Coordinates[1] + dy, Coordinates[2], Coordinates[3]]);
    }

    internal BoxLabel? AnchoredCopy(AnchoredGridCell cell, GridPoint sourceCenter, int width, int height, int classId)
    {
        var corners = Corners.Select(point => cell.Map(new(point.X * width, point.Y * height), sourceCenter)).ToArray();
        if (!AnchoredGrid.Inside(corners, width, height))
            return null;
        if (Rotated)
            return new(classId, [.. corners.SelectMany(point => new[]
            {
                Math.Clamp(point.X / width, 0, 1), Math.Clamp(point.Y / height, 0, 1)
            })]);
        return Rectangle(classId, new(corners.Min(point => point.X) / width, corners.Min(point => point.Y) / height),
            new(corners.Max(point => point.X) / width, corners.Max(point => point.Y) / height));
    }

    internal bool Contains(BoxPoint location)
    {
        const double epsilon = 1e-12;
        var corners = Corners;
        bool positive = false;
        bool negative = false;
        for (int i = 0; i < corners.Length; i++)
        {
            var start = corners[i];
            var end = corners[(i + 1) % corners.Length];
            var cross = (end.X - start.X) * (location.Y - start.Y) - (end.Y - start.Y) * (location.X - start.X);
            positive |= cross > epsilon;
            negative |= cross < -epsilon;
        }
        return !(positive && negative);
    }
}

internal sealed class BoxEditing
{
    private const int UndoLimit = 50;
    private readonly List<ImmutableArray<BoxLabel>> undo = [];
    private readonly Stack<ImmutableArray<BoxLabel>> redo = new();
    private ImmutableArray<BoxLabel> saved;

    internal BoxEditing(IEnumerable<BoxLabel> values)
    {
        Rows = [.. values];
        saved = Rows;
    }

    internal ImmutableArray<BoxLabel> Rows { get; private set; }
    internal bool IsDirty => Rows != saved && !Rows.SequenceEqual(saved);
    internal bool CanUndo => undo.Count != 0;
    internal bool CanRedo => redo.Count != 0;

    internal int Add(BoxLabel label)
    {
        ReplaceRows(Rows.Add(label));
        return Rows.Length - 1;
    }

    internal int Duplicate(int index, int width, int height)
    {
        if ((uint)index >= Rows.Length || width <= 0 || height <= 0) return -1;
        var seed = Rows[index];
        var corners = seed.Corners;
        int w = 1 + (int)Math.Ceiling((corners.Max(p => p.X) - corners.Min(p => p.X)) * width);
        int h = 1 + (int)Math.Ceiling((corners.Max(p => p.Y) - corners.Min(p => p.Y)) * height);
        // Use conservative axis-aligned bounds even for rotated boxes.
        foreach (var (dx, dy) in new[] { (w, 0), (0, h), (-w, 0), (0, -h), (w, h), (-w, h), (-w, -h), (w, -h) })
        {
            if (seed.GridCopy(dx, dy, width, height) is not { } copy) continue;
            var points = copy.Corners;
            double left = points.Min(p => p.X), top = points.Min(p => p.Y),
                right = points.Max(p => p.X), bottom = points.Max(p => p.Y);
            if (!Rows.Any(row =>
                {
                    var other = row.Corners;
                    return other.Min(p => p.X) < right && other.Max(p => p.X) > left &&
                           other.Min(p => p.Y) < bottom && other.Max(p => p.Y) > top;
                })) return Add(copy);
        }
        return -1;
    }

    internal bool DeleteAt(BoxPoint point)
    {
        if (!double.IsFinite(point.X) || !double.IsFinite(point.Y) || point != point.Clamp()) return false;
        int index = HitTest(point);
        if (index < 0) return false;
        Delete(index);
        return true;
    }

    internal bool ApplyGrid(IEnumerable<BoxLabel> copies, int? replaceIndex = null)
    {
        var next = (replaceIndex is int index ? Rows.RemoveAt(index) : Rows).AddRange(copies);
        if (next.SequenceEqual(Rows))
            return false;
        ReplaceRows(next);
        return true;
    }

    internal void Replace(int index, BoxLabel label)
    {
        if (Rows[index] == label)
            return;
        ReplaceRows(Rows.SetItem(index, label));
    }

    internal void Delete(int index) => ReplaceRows(Rows.RemoveAt(index));

    internal int HitTest(BoxPoint point)
    {
        for (int index = Rows.Length - 1; index >= 0; index--)
        {
            if (Rows[index].Contains(point))
                return index;
        }
        return -1;
    }

    internal bool Undo()
    {
        if (!CanUndo)
            return false;
        redo.Push(Rows);
        Rows = undo[^1];
        undo.RemoveAt(undo.Count - 1);
        return true;
    }

    internal bool Redo()
    {
        if (!CanRedo)
            return false;
        undo.Add(Rows);
        Rows = redo.Pop();
        return true;
    }

    internal void MarkSaved() => saved = Rows;

    internal void RestoreDraft(IEnumerable<BoxLabel> values)
    {
        var next = values.ToImmutableArray();
        if (!Rows.SequenceEqual(next))
            ReplaceRows(next);
    }

    private void ReplaceRows(ImmutableArray<BoxLabel> next)
    {
        undo.Add(Rows);
        if (undo.Count > UndoLimit)
            undo.RemoveAt(0);
        redo.Clear();
        Rows = next;
    }
}
