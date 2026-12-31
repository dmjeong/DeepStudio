using DeepStudio.App;

static void Require(bool condition, string message)
{
    if (!condition)
        throw new InvalidOperationException(message);
}

var box = BoxLabel.Rectangle(0, new(.7, .6), new(.25, .2));
Require(box.Contains(new(.5, .4)) && !box.Contains(new(.75, .44)), "Axis box must be easy to select.");
var translated = box.Moved(new(.5, .4), new(-2, 5));
Require(translated.Corners.Min(point => point.X) >= -1e-10 && translated.Corners.Max(point => point.Y) <= 1,
    "Moving axis boxes must stop at image edges.");

const double width = 960;
const double height = 480;
var oriented = BoxLabel.Oriented(1, new(.2, .2), new(.65, .35), new(.25, .65), width, height)
    ?? throw new InvalidOperationException("Expected an oriented box.");
var a = oriented.Corners[0];
var b = oriented.Corners[1];
var c = oriented.Corners[2];
Require(Math.Abs((b.X - a.X) * (c.X - b.X) * width * width + (b.Y - a.Y) * (c.Y - b.Y) * height * height) < 1e-8,
    "Adjacent edges have to be perpendicular in non-square pixel space.");
Require(oriented.Contains(new(.44, .4)) && !oriented.Contains(new(.63, .24)), "Use the rotated quadrilateral itself for selection.");
Require(BoxLabel.Oriented(1, new(.1, .1), new(.8, .12), new(0, 1), width, height) is null,
    "Reject oriented boxes extending outside the image instead of clipping their geometry.");

var constructFresh = Enumerable.Range(0, 1).Select(_ => BoxLabel.Rectangle(0, new(.25, .2), new(.7, .6)));
var editing = new BoxEditing(constructFresh);
Require(!editing.IsDirty && editing.HitTest(new(.5, .4)) == 0, "Opening an existing document is not an edit.");
editing.RestoreDraft([box]);
Require(!editing.IsDirty && !editing.CanUndo, "Reloading identical coordinates must not create a phantom edit.");
var shifted = box.Moved(new(0, 0), new(1e-10, 0));
Require(shifted != box && shifted.SameGridPosition(box) && !box.SameGridPosition(box with { ClassId = 1 }),
    "Grid duplicate detection tolerates roundoff without hiding exact edits or other classes.");
editing.Replace(0, shifted);
Require(editing.IsDirty && editing.Undo() && editing.CanRedo, "A real coordinate change remains undoable.");
editing.RestoreDraft([box]);
Require(!editing.IsDirty && editing.CanRedo, "A no-op draft must preserve redo history.");
int selected = editing.Add(oriented);
Require(selected == 1 && editing.IsDirty && editing.CanUndo, "Adding an object updates undo history.");
Require(editing.HitTest(new(.44, .4)) == 1, "Choose the topmost object where boxes overlap.");
Require(editing.Undo() && !editing.IsDirty && editing.Redo() && editing.IsDirty, "Undo/redo should restore exact content.");
editing.Replace(0, box with { ClassId = 3 });
editing.MarkSaved();
editing.Delete(0);
Require(editing.IsDirty && editing.Undo() && !editing.IsDirty, "Deleting and undoing a saved object preserves the saved revision state.");
editing.Replace(0, box with { ClassId = 4 });
Require(!editing.CanRedo, "A new edit invalidates redo.");
var small = BoxLabel.Rectangle(3, new(.80, .79), new(.98, .98));
var twin = new BoxEditing([small]);
Require(twin.Duplicate(0, 512, 320) == 1 && twin.Rows[1].ClassId == 3 &&
        twin.Rows[1].Corners.Max(p => p.X) < .8 &&
        twin.Rows[1].Corners.All(p => p.X >= 0 && p.X <= 1 && p.Y >= 0 && p.Y <= 1),
        "duplicate near bottom right chooses free pixels to the left");
Require(twin.Undo() && !twin.CanUndo && twin.Redo(), "duplicate is a single undo step");
var full = new BoxEditing([BoxLabel.Rectangle(2, new(0, 0), new(1, 1))]);
Require(full.Duplicate(0, 60, 40) == -1 && !full.IsDirty, "full frame copy is not clipped");
var overlap = new BoxEditing([box, oriented]);
Require(!overlap.DeleteAt(new(.01, .01)) && !overlap.DeleteAt(new(-1, .2)) && !overlap.IsDirty,
    "erase on empty or out-of-range pixels must do nothing");
Require(overlap.DeleteAt(new(.44, .4)) && overlap.Rows.Length == 1 && overlap.Rows[0] == box &&
    overlap.Undo() && overlap.Rows[1] == oriented && !overlap.IsDirty, "erase top-most only with exact undo");
var smallObb = BoxLabel.Oriented(1, new(.05, .05), new(.17, .12), new(.02, .25), width, height)!;
var repeated = new BoxEditing([smallObb]);
Require(repeated.Duplicate(0, (int)width, (int)height) == 1 && repeated.Rows[1].Rotated &&
        repeated.Rows[1].Corners.All(p => p.X is >= 0 and <= 1 && p.Y is >= 0 and <= 1),
        "OBB duplicating retains valid geometry");
for (int corner = 0; corner < 4; corner++)
{
    var delta = repeated.Rows[1].Corners[corner].X - smallObb.Corners[corner].X;
    Require(Math.Abs(delta - (repeated.Rows[1].Corners[0].X - smallObb.Corners[0].X)) < 1e-10 &&
            repeated.Rows[1].Corners[corner].Y == smallObb.Corners[corner].Y,
            "rotation does not change during duplication");
}
var grid = AnnotationGrid.Copies(2, 2, 40, 24).ToArray();
Require(grid.Length == 3 && grid[0] == new GridCopy(1, 2, 40, 0) && grid[2] == new GridCopy(2, 2, 40, 24),
    "Grid uses original-pixel pitch and does not replace its seed");
var regularCopy = box.GridCopy(40, 24, (int)width, (int)height);
Require(regularCopy is not null && regularCopy.Coordinates[2..].SequenceEqual(box.Coordinates[2..]),
    "Axis-aligned grid copies preserve width and height");
var copies = grid.Select(cell => oriented.GridCopy(cell.X, cell.Y, (int)width, (int)height)
    ?? throw new InvalidOperationException("Expected an in-bounds copy.")).ToArray();
for (int i = 0; i < copies[2].Corners.Length; i++)
    Require(Math.Abs((copies[2].Corners[i].X - oriented.Corners[i].X) * width - 40) < 1e-9 &&
        Math.Abs((copies[2].Corners[i].Y - oriented.Corners[i].Y) * height - 24) < 1e-9,
        "OBB translations retain every vertex and its angle");
Require(oriented.GridCopy(900, 0, (int)width, (int)height) is null, "Grid never clips out-of-frame boxes");
var batch = new BoxEditing([oriented]);
Require(batch.ApplyGrid(copies) && batch.Rows.Length == 4 && batch.Rows[0] == oriented, "One edit adds all grid copies");
Require(batch.Undo() && batch.Rows.Length == 1 && !batch.CanUndo && batch.Redo() && batch.Rows.Length == 4,
    "The grid has one undo/redo transaction");

static bool Near(GridPoint a, GridPoint b) => (a - b).Length < 1e-8;

GridPoint origin = new(30, 30), columnEnd = new(120, 55), rowEnd = new(48, 155), far = new(106, 145);
var slanted = AnchoredGrid.Create(3, 3, origin, columnEnd, rowEnd);
Require(Near(slanted[0].Center, origin) && Near(slanted[2].Center, columnEnd) &&
    Near(slanted[6].Center, rowEnd) && Near(slanted[8].Center, columnEnd + rowEnd - origin),
    "Three pixel anchors preserve slanted row and column directions.");
var perspective = AnchoredGrid.Create(3, 3, origin, columnEnd, rowEnd, far);
Require(Near(perspective[0].Center, origin) && Near(perspective[2].Center, columnEnd) &&
    Near(perspective[6].Center, rowEnd) && Near(perspective[8].Center, far) &&
    !Near(perspective[4].Center, slanted[4].Center), "The fourth corner controls the perspective interior.");
GridPoint source = new(36, 39);
Require(Near(perspective[4].InverseMap(perspective[4].Map(source, origin), origin), source),
    "Perspective footprint coordinates round-trip in the original pixel space.");
var singleColumn = AnchoredGrid.Create(2, 1, origin, origin, rowEnd);
Require(Near(singleColumn[1].Center, rowEnd) &&
    Math.Abs(GridPoint.Cross(singleColumn[1].Right, singleColumn[1].Down) - 1) < 1e-8,
    "A one-column grid keeps a unit perpendicular footprint axis.");
try
{
    AnchoredGrid.Create(2, 2, origin, columnEnd, rowEnd, new(25, 25));
    throw new InvalidOperationException("Crossed perspective anchors must be rejected.");
}
catch (ArgumentException) { }

var anchored = BoxLabel.Rectangle(1, new(22 / width, 22 / height), new(38 / width, 38 / height));
var anchoredSeed = anchored.AnchoredCopy(perspective[0], origin, (int)width, (int)height, 2)
    ?? throw new InvalidOperationException("Expected valid seed.");
var anchoredCopy = anchored.AnchoredCopy(perspective[4], origin, (int)width, (int)height, 1)
    ?? throw new InvalidOperationException("Expected valid perspective copy.");
var outside = perspective[2] with { Center = new(width, 30) };
Require(anchored.AnchoredCopy(outside, origin, (int)width, (int)height, 1) is null,
    "A perspective box extending beyond an image edge must be skipped.");
var anchoredBatch = new BoxEditing([anchored]);
Require(anchoredBatch.ApplyGrid([anchoredSeed, anchoredCopy], replaceIndex: 0) &&
    anchoredBatch.Rows[0].ClassId == 2 && anchoredBatch.Rows.Length == 2 &&
    anchoredBatch.Undo() && anchoredBatch.Rows[0] == anchored && anchoredBatch.Rows.Length == 1 &&
    anchoredBatch.Redo() && anchoredBatch.Rows.Length == 2, "The anchored grid commits and restores its replacement and copies together.");
Console.WriteLine("Axis-aligned and oriented box geometry and edit history passed.");
