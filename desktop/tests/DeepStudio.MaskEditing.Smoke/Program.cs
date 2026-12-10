using System.Diagnostics;
using DeepStudio.App;

CheckStrokeAndErase();
CheckLineGeometry();
CheckLargeStroke();
CheckConnectedFill();
CheckSquareBrush();
CheckDraftRecovery();
CheckMaskGrid();
CheckMaskProposal();
Console.WriteLine("Mask editing checks passed.");

static void CheckStrokeAndErase()
{
    byte[] initial = new byte[20];
    initial[7] = 255;
    var mask = new MaskEditing(5, 4, initial);
    initial[0] = 9;
    Require(mask.Pixels.Span[0] == 0, "the editor owns its pixels");

    mask.BeginStroke(1, 1, 1, 3);
    Require(mask.DirtyRegion == new MaskRect(0, 0, 2, 3), "dirty rectangle in source pixels");
    mask.ContinueStroke(9, 1);
    Require(mask.HasActiveStroke && mask.IsDirty && !mask.CanUndo, "live stroke state");
    Require(mask.EndStroke(), "paint committed");
    Require(mask.Pixels.Span[7] == 255 && mask.Pixels.Span[9] == 3, "ignore protected and right edge painted");
    Require(mask.Undo() && !mask.IsDirty && mask.CanRedo, "undo to exact saved state");
    Require(mask.Pixels.Span[7] == 255 && mask.Pixels.Span[9] == 0, "undo preserves ignore");

    mask.BeginStroke(2, 1, 0, 0);
    Require(!mask.EndStroke() && mask.CanRedo, "no-op erase preserves redo");
    Require(mask.Redo(), "redo available");
    mask.MarkSaved();
    Require(!mask.IsDirty && mask.CanUndo, "save sets dirty baseline without clearing history");

    mask.BeginStroke(4, 1, 0, 0);
    mask.ContinueStroke(2, 1);
    Require(mask.EndStroke(), "erase committed");
    Require(mask.Pixels.Span[9] == 0 && mask.Pixels.Span[7] == 255, "erase restores background only");
    Require(mask.Undo() && !mask.IsDirty && mask.CanRedo, "undo erase returns to saved state");

    mask.BeginStroke(4, 1, 0, 255);
    Require(mask.Pixels.Span[9] == 255, "new ignore index can be painted");
    mask.CancelStroke();
    Require(mask.Pixels.Span[9] == 3 && !mask.IsDirty && mask.CanRedo, "cancel restores interrupted stroke");
    Require(mask.Undo() && mask.IsDirty, "moving across the save revision is dirty");
    mask.BeginStroke(0, 0, 0, 7);
    Require(mask.EndStroke() && mask.IsDirty && !mask.CanRedo, "branch discards redo without reusing a revision");
}

static void CheckLineGeometry()
{
    const int width = 15;
    const int height = 11;
    var random = new Random(2773);
    for (int test = 0; test < 500; test++)
    {
        byte[] pixels = new byte[width * height];
        pixels[random.Next(pixels.Length)] = 255;
        int x0 = random.Next(width);
        int y0 = random.Next(height);
        int x1 = random.Next(width);
        int y1 = random.Next(height);
        int radius = random.Next(6);
        var mask = new MaskEditing(width, height, pixels);
        mask.BeginStroke(x0, y0, radius, 1);
        mask.ContinueStroke(x1, y1);
        mask.EndStroke();

        int length = Math.Max(Math.Abs(x1 - x0), Math.Abs(y1 - y0));
        for (int step = 0; step <= length; step++)
        {
            double ratio = length == 0 ? 0.0 : (double)step / length;
            int cx = x0 + (int)Math.Round((x1 - x0) * ratio, MidpointRounding.AwayFromZero);
            int cy = y0 + (int)Math.Round((y1 - y0) * ratio, MidpointRounding.AwayFromZero);
            for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int dx = x - cx;
                int dy = y - cy;
                int index = y * width + x;
                if (dx * dx + dy * dy <= radius * radius && pixels[index] != 255)
                    pixels[index] = 1;
            }
        }

        Require(mask.Pixels.Span.SequenceEqual(pixels), $"painted outline {test}");
    }
}

static void CheckLargeStroke()
{
    var mask = new MaskEditing(3840, 2160, new byte[3840 * 2160]);
    var clock = Stopwatch.StartNew();
    mask.BeginStroke(0, 400, 128, 4);
    mask.ContinueStroke(3839, 400);
    mask.EndStroke();
    Console.WriteLine($"3840×2160, radius 128, full-width stroke: {clock.Elapsed.TotalMilliseconds:F1} ms.");

    Require(mask.Pixels.Span[400 * 3840] == 4 && mask.Pixels.Span[401 * 3840 - 1] == 4, "paint spans both edges");
    Require(mask.Pixels.Span[272 * 3840 + 1919] == 4 && mask.Pixels.Span[271 * 3840 + 1919] == 0, "exact circle radius");
    Require(mask.Undo(), "large stroke still undoable");
    Require(mask.Pixels.Span.IndexOfAnyExcept((byte)0) == -1, "large stroke pixels restored");
}

static void CheckConnectedFill()
{
    byte[] initial =
    [
        0,   0, 2, 0, 0,
        0, 255, 2, 0, 0,
        0,   0, 0, 0, 0,
        3,   3, 0, 2, 0,
    ];
    byte[] locks = [0, 1 << 4, 1 << 1];
    var mask = new MaskEditing(5, 4, initial, locks);
    Require(!mask.FillConnected(1, 1, 1), "ignore seed is protected");
    Require(!mask.FillConnected(2, 2, 1), "lock seed is protected");
    Require(mask.FillConnected(0, 0, 1), "first foreground class fills a connected region");
    Require(mask.DirtyRegion == new MaskRect(0, 0, 2, 3), "fill updates original pixel bounds");
    byte[] expected = [1, 1, 2, 0, 0, 1, 255, 2, 0, 0, 1, 1, 0, 0, 0, 3, 3, 0, 2, 0];
    Require(mask.Pixels.Span.SequenceEqual(expected), "fill honors class, ignore and lock boundaries");
    Require(!mask.FillConnected(0, 0, 1) && mask.DirtyRegion is null, "unchanged fill is a no-op");
    Require(mask.Undo() && !mask.CanUndo && mask.Pixels.Span.SequenceEqual(initial), "one undo restores the entire fill");
    Require(mask.Redo() && mask.Pixels.Span.SequenceEqual(expected), "one redo restores the entire fill");

    var diagonal = new MaskEditing(2, 2, [0, 2, 2, 0]);
    Require(diagonal.FillConnected(0, 0, 1) && diagonal.Pixels.Span[3] == 0, "only edge-connected pixels are filled");
}

static void CheckSquareBrush()
{
    var mask = new MaskEditing(5, 5, new byte[25]);
    mask.BeginStroke(1, 1, 1, 4, square: true);
    mask.ContinueStroke(2, 1);
    mask.EndStroke();
    Require(mask.Pixels.Span[0] == 4 && mask.Pixels.Span[2 * 5 + 3] == 4 &&
        mask.Pixels.Span[2 * 5 + 4] == 0, "square brush preserves corners throughout the stroke");
    Require(mask.Undo() && mask.Pixels.Span.IndexOfAnyExcept((byte)0) == -1, "square brush undo restores every pixel");
}

static void CheckMaskGrid()
{
    byte[] initial = new byte[7 * 5];
    initial[0] = initial[1] = initial[7] = 1;
    initial[3 * 7 + 3] = 255;
    var mask = new MaskEditing(7, 5, initial);
    var seed = mask.GridSeed(0, 0) ?? throw new InvalidOperationException("foreground component missing");
    Require(mask.GridSeed(2, 0) is null, "background cannot be a grid seed");
    Require(seed.Bounds == new MaskRect(0, 0, 2, 2), "seed bounds are in original pixels");
    Require(mask.AddGridCopies(seed, AnnotationGrid.Copies(2, 3, 3, 3)) == 2, "only valid disjoint mask copies are created");
    Require(mask.Pixels.Span[4] == 1 && mask.Pixels.Span[7 + 3] == 1 && mask.Pixels.Span[7 + 4] == 0,
        "mask grid preserves the exact L shape");
    Require(mask.Pixels.Span[3 * 7 + 3] == 255 && mask.Pixels.Span[3 * 7 + 4] == 0,
        "mask grid leaves an entire copy unapplied when it overlaps protected pixels");
    Require(mask.Undo() && !mask.CanUndo && mask.Pixels.Span.SequenceEqual(initial), "mask grid uses one undo");
    Require(mask.Redo() && mask.Pixels.Span[4] == 1, "mask grid uses one redo");
}

static void CheckMaskProposal()
{
    byte[] initial = [0, 2, 255, 0, 0, 0, 3, 0];
    byte[] candidate = [255, 255, 255, 255, 0, 255, 255, 255];
    byte[] expected = [1, 2, 255, 0, 0, 1, 3, 1];
    var editor = new MaskEditing(4, 2, initial, [1 << 3]);
    var preview = editor.BackgroundProposal(candidate);
    Require(preview.SequenceEqual(new byte[] { 255, 0, 0, 0, 0, 255, 0, 255 }) && !editor.IsDirty,
        "preview excludes existing answers, ignore labels and locked pixels without changing the document");
    Require(editor.ApplyProposal(candidate, 1) && editor.Pixels.Span.SequenceEqual(expected),
        "SAM2 proposal replaces only unlocked background with the first defect class");
    Require(editor.Undo() && editor.Pixels.Span.SequenceEqual(initial) && !editor.CanUndo && editor.Redo() &&
        editor.Pixels.Span.SequenceEqual(expected), "entire proposal uses one undo and redo operation");
}

static void Require(bool valid, string description)
{
    if (!valid)
        throw new InvalidOperationException("Failed check: " + description);
}

// A concave mask is committed as one edit and respects the existing ignore label.
var polygonInput = new byte[8 * 8];
polygonInput[2 * 8 + 2] = 255;
var polygon = new MaskEditing(8, 8, polygonInput);
MaskPoint[] vertices = [new(1, 1), new(7, 1), new(7, 3), new(4, 3), new(4, 7), new(1, 7)];
if (!polygon.FillPolygon(vertices, 2) || polygon.Pixels.Span[2 * 8 + 2] != 255 ||
    polygon.Pixels.Span[2 * 8 + 5] != 2 || polygon.Pixels.Span[5 * 8 + 5] != 0 ||
    polygon.Pixels.Span[5 * 8 + 2] != 2 || !polygon.Undo() ||
    !polygon.Pixels.Span.SequenceEqual(polygonInput) || !polygon.Redo())
    throw new InvalidOperationException("Concave polygon fill, ignore protection or polygon history failed.");
Console.WriteLine("Polygon fill committed and restored correctly.");


static void CheckDraftRecovery()
{
    var temp = Directory.CreateTempSubdirectory("deepstudio-draft-");
    try
    {
        string image = Path.Combine(temp.FullName, "검사.png");
        string project = Path.Combine(temp.FullName, "검사.dvproj");
        File.WriteAllBytes(image, [1, 2, 3]);
        var origin = DraftOrigin.Read(project, image, "segment", "mask-revision", "background,crack");
        string archive = AnnotationDraft.Location(temp.FullName, origin);
        new AnnotationDraft(origin, [0, 2, 255, 0], null).Save(archive);
        var editor = new MaskEditing(4, 1, [0, 0, 255, 0]);
        var recovered = AnnotationDraft.Restore(archive, origin);
        editor.RestoreDraft(recovered.Pixels);
        Require(editor.IsDirty && editor.Pixels.Span.SequenceEqual(new byte[] { 0, 2, 255, 0 }),
            "draft restores editable pixels without committing ground truth");
        try
        {
            AnnotationDraft.Restore(archive, origin with { Revision = "changed-on-disk" });
            throw new Exception("stale draft accepted");
        }
        catch (InvalidDataException) { }
        var protectedMask = new MaskEditing(4, 1, [0, 0, 255, 0], [2]);
        try
        {
            protectedMask.RestoreDraft(recovered.Pixels);
            throw new Exception("draft touched locked pixels");
        }
        catch (ArgumentException) { }
        Require(!protectedMask.IsDirty && protectedMask.Pixels.Span[1] == 0, "locked draft is rejected before changing pixels");
        Require(File.Exists(archive) && !temp.EnumerateFiles("*.tmp").Any(), "the staged draft is replaced atomically");
    }
    finally { temp.Delete(recursive: true); }
}
