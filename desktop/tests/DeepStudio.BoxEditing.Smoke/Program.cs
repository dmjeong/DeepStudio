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
Console.WriteLine("Axis-aligned and oriented box geometry and edit history passed.");
