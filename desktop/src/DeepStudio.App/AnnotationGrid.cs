namespace DeepStudio.App;

internal readonly record struct GridCopy(int Row, int Column, int X, int Y);

internal static class AnnotationGrid
{
    internal static IEnumerable<GridCopy> Copies(int rows, int columns, int pitchX, int pitchY)
    {
        if (rows is < 1 or > 128 || columns is < 1 or > 128 || rows * columns > 4096 || pitchX < 1 || pitchY < 1)
            throw new ArgumentException("행·열은 1~128, 전체 4096개 이하여야 하며 간격은 1px 이상이어야 합니다.");
        for (int row = 0; row < rows; row++)
        for (int column = 0; column < columns; column++)
        {
            if (row == 0 && column == 0)
                continue;
            long x = (long)column * pitchX;
            long y = (long)row * pitchY;
            yield return new(row + 1, column + 1, (int)Math.Min(x, int.MaxValue), (int)Math.Min(y, int.MaxValue));
        }
    }
}

internal readonly record struct GridPoint(double X, double Y)
{
    internal double Length => Math.Sqrt(X * X + Y * Y);
    internal bool IsFinite => double.IsFinite(X) && double.IsFinite(Y);
    public static GridPoint operator +(GridPoint a, GridPoint b) => new(a.X + b.X, a.Y + b.Y);
    public static GridPoint operator -(GridPoint a, GridPoint b) => new(a.X - b.X, a.Y - b.Y);
    public static GridPoint operator *(GridPoint point, double scale) => new(point.X * scale, point.Y * scale);
    public static GridPoint operator /(GridPoint point, double scale) => point * (1 / scale);
    internal static double Cross(GridPoint a, GridPoint b) => a.X * b.Y - a.Y * b.X;
}

internal readonly record struct AnchoredGridCell(int Row, int Column, GridPoint Center, GridPoint Right, GridPoint Down)
{
    internal bool IsSeed => Row == 1 && Column == 1;
    internal GridPoint Map(GridPoint point, GridPoint sourceCenter) =>
        Center + Right * (point.X - sourceCenter.X) + Down * (point.Y - sourceCenter.Y);

    internal GridPoint InverseMap(GridPoint point, GridPoint sourceCenter)
    {
        var offset = point - Center;
        double determinant = GridPoint.Cross(Right, Down);
        return sourceCenter + new GridPoint(GridPoint.Cross(offset, Down), GridPoint.Cross(Right, offset)) / determinant;
    }

    internal GridPoint[] Corners(GridPoint sourceCenter, double width, double height)
    {
        var half = new GridPoint(width / 2, height / 2);
        return [Map(sourceCenter - half, sourceCenter),
            Map(sourceCenter + new GridPoint(half.X, -half.Y), sourceCenter),
            Map(sourceCenter + half, sourceCenter),
            Map(sourceCenter + new GridPoint(-half.X, half.Y), sourceCenter)];
    }
}

internal static class AnchoredGrid
{
    private const double Epsilon = 1e-10;

    internal static IReadOnlyList<AnchoredGridCell> Create(int rows, int columns, GridPoint origin,
        GridPoint columnEnd, GridPoint rowEnd, GridPoint? farCorner = null)
    {
        if (rows is < 1 or > 128 || columns is < 1 or > 128 || rows * columns > 4096)
            throw new ArgumentException("행·열은 1~128, 전체 4096개 이하여야 합니다.");
        if (!origin.IsFinite || !columnEnd.IsFinite || !rowEnd.IsFinite || farCorner is { IsFinite: false })
            throw new ArgumentException("격자 기준점은 유한한 원본 좌표여야 합니다.");
        if (farCorner is not null && (columns < 2 || rows < 2))
            throw new ArgumentException("원근 격자는 가로·세로에 각각 두 칸 이상이 필요합니다.");

        var u = columns > 1 ? (columnEnd - origin) / (columns - 1) : new GridPoint(1, 0);
        var v = rows > 1 ? (rowEnd - origin) / (rows - 1) : new GridPoint(0, 1);
        if (u.Length < Epsilon || v.Length < Epsilon)
            throw new ArgumentException("격자 끝점이 첫 칸 중심과 겹칩니다.");
        // For a one-dimensional strip the unused perpendicular still defines the seed width.
        if (columns == 1 && rows > 1) u = new GridPoint(v.Y, -v.X) / v.Length;
        if (rows == 1 && columns > 1) v = new GridPoint(-u.Y, u.X) / u.Length;
        var horizontal = u / u.Length;
        var vertical = v / v.Length;
        if (Math.Abs(GridPoint.Cross(horizontal, vertical)) < Epsilon)
            throw new ArgumentException("가로·세로 기준점이 같은 직선에 있습니다.");

        var projection = farCorner is { } far ? Projection.FromCorners(origin, columnEnd, rowEnd, far) : null;
        var cells = new List<AnchoredGridCell>(rows * columns);
        for (int row = 0; row < rows; row++)
        for (int column = 0; column < columns; column++)
        {
            if (projection is null)
            {
                cells.Add(new(row + 1, column + 1, origin + u * column + v * row, horizontal, vertical));
                continue;
            }
            // Endpoints define a homography in unit-grid coordinates. Its local derivatives
            // transform a seed footprint consistently at each chip centre.
            double x = (double)column / (columns - 1);
            double y = (double)row / (rows - 1);
            double denominator = 1 + projection.G * x + projection.H * y;
            var center = (projection.Origin + projection.Column * x + projection.Row * y) / denominator;
            var right = (projection.Column - center * projection.G) / (denominator * (columns - 1) * u.Length);
            var down = (projection.Row - center * projection.H) / (denominator * (rows - 1) * v.Length);
            if (!center.IsFinite || !right.IsFinite || !down.IsFinite ||
                Math.Abs(GridPoint.Cross(right, down)) < Epsilon)
                throw new ArgumentException("원근 격자가 무한대 경계를 통과하거나 칸이 한 직선으로 접힙니다.");
            cells.Add(new(row + 1, column + 1, center, right, down));
        }
        return cells;
    }

    internal static bool Inside(IReadOnlyList<GridPoint> corners, int width, int height) => corners.All(p =>
        p.IsFinite && p.X >= -Epsilon && p.X <= width + Epsilon && p.Y >= -Epsilon && p.Y <= height + Epsilon);

    private sealed record Projection(GridPoint Origin, GridPoint Column, GridPoint Row, double G, double H)
    {
        internal static Projection FromCorners(GridPoint origin, GridPoint column, GridPoint row, GridPoint far)
        {
            // A usable perspective grid has a convex outline and no projective horizon
            // inside the marked chip centres.
            GridPoint[] corners = [origin, column, far, row];
            var turns = Enumerable.Range(0, corners.Length).Select(i =>
                GridPoint.Cross(corners[(i + 1) % 4] - corners[i], corners[(i + 2) % 4] - corners[(i + 1) % 4])).ToArray();
            if (!(turns.All(turn => turn > Epsilon) || turns.All(turn => turn < -Epsilon)))
                throw new ArgumentException("원근 기준점이 겹치거나 사각형 순서가 뒤집혔습니다.");
            var alongColumn = column - far;
            var alongRow = row - far;
            var offset = origin - column - row + far;
            double divisor = GridPoint.Cross(alongColumn, alongRow);
            double g = GridPoint.Cross(offset, alongRow) / divisor;
            double h = GridPoint.Cross(alongColumn, offset) / divisor;
            if (1 + g < Epsilon || 1 + h < Epsilon || 1 + g + h < Epsilon)
                throw new ArgumentException("원근 격자가 무한대 경계를 통과합니다.");
            return new(origin, column * (1 + g) - origin, row * (1 + h) - origin, g, h);
        }
    }
}
