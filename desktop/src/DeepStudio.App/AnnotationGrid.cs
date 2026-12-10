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
