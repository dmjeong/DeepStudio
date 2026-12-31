using System.Diagnostics;
using DeepStudio.App;

CheckRectangleAndDuplicate();
CheckStrokeAndErase();
CheckLineGeometry();
CheckLargeStroke();
CheckConnectedFill();
CheckSquareBrush();
CheckBrushScope();
CheckComponentEditing();
CheckImageLabelList();
CheckDraftRecovery();
CheckMaskGrid();
CheckAnchoredMaskGrid();
CheckMaskProposal();
Console.WriteLine("Mask editing checks passed.");

static void CheckRectangleAndDuplicate()
{
    byte[] pixels = new byte[24];
    pixels[1] = 3;
    pixels[8] = 255;
    var edit = new MaskEditing(8, 3, pixels, [0b100, 0, 0]);
    Require(edit.FillRectangle(2, 1, -100, -100, 1), "reverse rectangle clips to source edge");
    Require(edit.Pixels.Span[0] == 1 && edit.Pixels.Span[1] == 3 && edit.Pixels.Span[2] == 0 &&
        edit.Pixels.Span[8] == 255 && edit.Pixels.Span[9] == 1 && edit.Pixels.Span[10] == 1 &&
        edit.DirtyRegion == new MaskRect(0, 0, 3, 2), "rectangle preserves labels, locks and ignore");
    Require(edit.Undo() && !edit.IsDirty && !edit.CanUndo && edit.Pixels.Span.SequenceEqual(pixels),
        "rectangle reverses in a single transaction");
    Require(!edit.FillRectangle(1, 0, 1, 0, 1) && edit.CanRedo && edit.Redo(), "empty edit preserves redo");
    var source = new MaskEditing(7, 2, [0,0,0,0,0,2,2, 0,0,0,0,0,2,0]);
    var seed = source.GridSeed(5, 0)!;
    var copy = source.Duplicate(seed);
    Require(copy is { Row: 0, Left: 2, Right: 3 } && source.Pixels.Span[9] == 2 && source.Pixels.Span[10] == 0,
        "copy near the right boundary retains holes and class");
    Require(source.Undo() && !source.CanUndo && !source.IsDirty && source.Redo(), "duplicate undo and redo");
    var locked = new MaskEditing(5, 1, [1, 1, 0, 0, 0], [0b10000]);
    Require(locked.Duplicate(locked.GridSeed(0, 0)!) == null && !locked.IsDirty, "no partial copy over locks");
    var occupied = new MaskEditing(5, 1, [1, 1, 0, 2, 0]);
    Require(occupied.Duplicate(occupied.GridSeed(0, 0)!) == null && !occupied.IsDirty, "no overlap");
    var adjacent = new MaskEditing(6, 1, [1, 1, 0, 0, 0, 1]);
    Require(adjacent.Duplicate(adjacent.GridSeed(0, 0)!) == null && !adjacent.IsDirty, "no merge");
    var immutable = new MaskEditing(5, 1, [1, 1, 0, 0, 0], [1]);
    Require(immutable.Duplicate(immutable.GridSeed(0, 0)!) == null && !immutable.IsDirty, "locked source not copied");
}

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

static void CheckBrushScope()
{
    byte[] initial = [0, 1, 1, 0, 2, 255, 0, 1, 0, 0, 0, 0];
    var mask = new MaskEditing(6, 2, initial, [1 << 2, 0]);
    mask.BeginStroke(3, 0, 6, 3, existingClass: 0);
    Require(mask.EndStroke() && mask.Pixels.Span[..6].SequenceEqual(new byte[] { 3, 1, 1, 3, 2, 255 }),
        "background brush leaves other classes, locked pixels, and ignore labels untouched");
    mask.BeginStroke(3, 0, 6, 0, existingClass: 2);
    Require(mask.EndStroke() && mask.Pixels.Span[..6].SequenceEqual(new byte[] { 3, 1, 1, 3, 0, 255 }),
        "class eraser changes only the selected class");
    var seed = mask.GridSeed(1, 0) ?? throw new InvalidOperationException("expected a connected region");
    mask.BeginStroke(1, 0, 6, 0, region: new MaskGridFootprint(seed));
    Require(mask.EndStroke() && mask.Pixels.Span[1] == 0 && mask.Pixels.Span[2] == 1 &&
        mask.Pixels.Span[7] == 0 && mask.Pixels.Span[3] == 3,
        "connected eraser retains surrounding classes and locked pixels");
    Require(mask.Undo() && mask.Undo() && mask.Undo() && mask.Pixels.Span.SequenceEqual(initial),
        "scoped brush and erase operations preserve the original undo state");
}

static void CheckComponentEditing()
{
    byte[] original = [1, 1, 0, 1, 255, 0, 1, 0, 0, 2, 2, 0];
    var editor = new MaskEditing(6, 2, original, [1 << 3, 0]);
    var selected = editor.GridSeed(0, 0) ?? throw new InvalidOperationException("expected an editable component");
    Require(editor.ReclassifyComponent(selected, 3) && editor.Pixels.Span[0] == 3 &&
        editor.Pixels.Span[6] == 3 && editor.Pixels.Span[3] == 1, "only the exact selected component is reclassified");
    var locked = editor.GridSeed(3, 0) ?? throw new InvalidOperationException("expected a locked component");
    Require(!editor.ReclassifyComponent(locked, 0) && editor.Pixels.Span[3] == 1, "locked components cannot be removed");
    Require(editor.Undo() && editor.Pixels.Span.SequenceEqual(original) && !editor.CanUndo,
        "selection edit preserves the entire one-step undo history");
    Require(editor.SnapToBoundary(new(2.2, .5), .4) == new MaskPoint(2, .5) &&
        editor.SnapToBoundary(new(2.7, 1.35), .2) == new MaskPoint(2.7, 1.35),
        "guide lock snaps to the nearest original-pixel foreground edge within its radius");
}

static void CheckImageLabelList()
{
    // Diagonal ties, touching classes, holes and a disconnected region of the same class.
    byte[] pixels = [1,1,0,1,2,0, 1,0,1,0,2,0, 0,255,0,2,2,0];
    var edit = new MaskEditing(6, 3, pixels, [1,0,0]);
    var rows = edit.ListRegions(edit.Pixels.ToArray(), [1,1,0], pixels, default);
    Require(rows.Count == 4 && rows[0].Locked && rows[0].VisiblePoint == 1 &&
        rows[0].Bounds == new MaskRect(0,0,2,2) && rows[3].VisiblePoint == -1,
        "one row per connected label with lock and hidden state");
    foreach (var row in rows)
    {
        var seed = edit.GridSeed(row.First % 6, row.First / 6);
        Require(seed is not null && seed.Bounds == row.Bounds && seed.ClassId == row.ClassId &&
            seed.Spans.Sum(span => span.Right - span.Left + 1) == row.Area,
            "label list matches the editable connected component");
    }
    Require(!edit.IsDirty && edit.Pixels.Span.SequenceEqual(pixels), "listing labels does not change the mask");
    Require(edit.FillConnected(3, 0, 0) && edit.ListRegions(edit.Pixels.ToArray(), [], null, default).Count == 3 &&
        edit.Undo() && edit.ListRegions(edit.Pixels.ToArray(), [], null, default).Count == 4, "list reflects erase and undo");
    var empty = new MaskEditing(3, 2, [255,0,0,0,255,0]);
    Require(empty.ListRegions(empty.Pixels.ToArray(), [], null, default).Count == 0, "ignore and background are not labels");
    using var cancelled = new CancellationTokenSource();
    cancelled.Cancel();
    try { edit.ListRegions(edit.Pixels.ToArray(), [], null, cancelled.Token); throw new Exception("cancelled scan ran"); }
    catch (OperationCanceledException) { }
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

static void CheckAnchoredMaskGrid()
{
    const int width = 20;
    byte[] original = new byte[width * width];
    original[width + 1] = original[width + 2] = original[2 * width + 1] = 1;
    original[width + 11] = 255;
    var mask = new MaskEditing(width, width, original);
    var seed = mask.GridSeed(1, 1) ?? throw new InvalidOperationException("foreground component missing");
    var footprint = new MaskGridFootprint(seed);
    var center = footprint.Center;
    var cells = AnchoredGrid.Create(2, 2, center, center + new GridPoint(10, 0), center + new GridPoint(0, 10));
    var placements = cells.Select(cell => footprint.Place(cell, width, width)
        ?? throw new InvalidOperationException("expected mask placement")).ToArray();
    Require(mask.ApplyGrid(seed, footprint, 2, true, placements) == 3,
        "anchored grid replaces the seed and copies only to unoccupied cells");
    Require(mask.Pixels.Span[width + 1] == 2 && mask.Pixels.Span[width + 11] == 255 &&
        mask.Pixels.Span[width + 12] == 0 && mask.Pixels.Span[11 * width + 2] == 2 &&
        mask.Pixels.Span[12 * width + 2] == 0, "seed class, original protection and empty corner are preserved");
    Require(mask.Undo() && mask.Pixels.Span.SequenceEqual(original) && !mask.CanUndo &&
        mask.Redo() && mask.Pixels.Span[11 * width + 2] == 2, "replacement and copies use one exact undo/redo transaction");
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
