"""Desktop protocol coverage for real segmentation candidates and learned dataset preparation."""
import base64
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from tests.test_segmentation_synthesis import make_fixture
from tests.test_studio_bridge import RemoteError, connection, wait_for_job
from core.project import ProjectManager
from gen.datagen_store import DataGenStore, checkpoint_decision, save_png, uid
from webapp.storage import digest, write_json


def run(call, project, kind, **options):
    job = call("start", {"project_path": project, "kind": kind, **options})
    result, _ = wait_for_job(call, job["id"])
    assert result["job"]["status"] == "completed", result
    return result["job"]["output"]


def test_reference_synthesis_desktop_workflow(tmp_path):
    source = make_fixture(tmp_path / "source")
    project = ProjectManager.get_active_filepath(source)
    with connection(tmp_path / "engine") as call:
        def page(action, **options):
            return call("synthesis_page", {"project_path": project, "action": action, **options})

        state = page("state")
        assert [row["name"] for row in state["classes"]][:2] == ["crack", "foreign material"]
        profile = run(call, project, "seg_synthesis", operation="analyze")["profile_id"]
        assert page("profile", profile_id=profile)["counts"]["train"]["1"] == 1
        batch = run(call, project, "seg_synthesis", operation="generate", profile_id=profile,
                    counts={"1": 1}, seed=123)["batch_id"]
        sample_id = page("batch", batch_id=batch)["samples"][0]["id"]
        identity = {"batch_id": batch, "sample_id": sample_id}
        sample = page("sample", **identity)
        assert sample["label"] == "crack"
        assert all(Path(path).is_file() for path in sample["paths"].values())
        shape = (sample["height"], sample["width"])
        indices = np.frombuffer(base64.b64decode(sample["indices_b64"]), np.uint8).copy().reshape(shape)
        indices[180:185, 300:310] = 1
        edit = base64.b64encode(indices.tobytes()).decode("ascii")
        with pytest.raises(RemoteError, match="크기"):
            page("review", **identity, status="pending", revision=sample["revision"], indices_b64="xx")
        updated = page("review", **identity, status="pending", revision=sample["revision"], indices_b64=edit)
        assert page("sample", **identity)["indices_b64"] == edit
        with pytest.raises(RemoteError, match="다른 창"):
            page("review", **identity, status="rejected", revision=sample["revision"])
        assert page("review", **identity, status="approved", revision=updated["revision"])["status"] == "approved"

        saved = run(call, project, "seg_synthesis", operation="save_images", batch_id=batch,
                    sample_ids=[sample_id], output_dir=str(tmp_path / "reviewed"))
        assert len(list(Path(saved["export_dir"]).rglob("*.png"))) == 2
        result = run(call, project, "seg_synthesis", operation="publish", batch_id=batch)
        published = ProjectManager.load(result["project_path"])
        assert len(list(Path(published.data.train_dir).glob("*.png"))) == 3
        assert len(list(Path(source.data.train_dir).glob("*.png"))) == 2
        for split in ("val", "test"):
            assert len(list(Path(getattr(published.data, split + "_dir")).glob("*.png"))) == 2


def test_learned_generation_desktop_workflow_without_cuda(tmp_path):
    source = make_fixture(tmp_path / "source")
    project = ProjectManager.get_active_filepath(source)
    with connection(tmp_path / "engine") as call:
        def manage(action, **values):
            return run(call, project, "datagen_manage", action=action, values=values)["result"]

        def page(action, **options):
            return call("learned_generation", {"project_path": project, "action": action, **options})

        item = manage("item", name="고객 불량", class_name="crack")
        mask = Image.new("L", (96, 48))
        ImageDraw.Draw(mask).rectangle((8, 12, 23, 30), fill=255)
        mask_folder = tmp_path / "masks"
        mask_folder.mkdir()
        mask.save(mask_folder / "sample.png")
        for number, split in enumerate(("train", "val")):
            folder = tmp_path / split
            folder.mkdir()
            Image.new("RGB", mask.size, (50 + number, 80, 90)).save(folder / "sample.png")
            assert manage("import", item_id=item["id"], folder=str(folder), masks=str(mask_folder),
                          role="defect", split=split, group=f"part-{number}")["imported"] == 1
        frozen = manage("freeze", item_id=item["id"])
        assert {row["split"] for row in frozen["images"]} == {"train", "val"}
        rows = page("state")
        assert rows["datasets"][0]["id"] == frozen["id"]
        preview = page("image", image_id=rows["images"][0]["id"])
        assert Path(preview["image"]).is_file()
        assert preview["mask"]["width"] == 96 and any(base64.b64decode(preview["mask"]["indices_b64"]))

        # Stage a model output shaped like the real CUDA generator manifest.
        # This exercises persistent review and publication without loading GPU weights.
        store = DataGenStore(source)
        key = uid()
        root = store.root / "samples" / key
        original = Image.new("RGB", mask.size, (60, 80, 90))
        generated = original.copy()
        generated.paste((150, 80, 90), mask=mask)
        for name, pixels in (("original", original), ("image", generated), ("allowed", mask),
                             ("requested", mask), ("changed", mask)):
            save_png(root / f"{name}.png", pixels)
        write_json(root / "manifest.json", {"id": key, "synthetic": True, "item_id": item["id"], "class_name": "crack",
                   "review": {"status": "pending", "mask": "", "reason": ""}, "crop_box": [0, 0, 96, 48],
                   "hashes": {path.name: digest(path) for path in root.glob("*.png")}})
        preview = page("sample", sample_id=key)
        assert preview["paths"].keys() == {"original", "image", "allowed", "requested", "changed"}
        assert manage("review", sample_id=key, status="approved", mask=preview["paths"]["requested"])["review"]["status"] == "approved"
        assert page("sample", sample_id=key)["review"]["status"] == "approved"
        published = manage("publish", sample_ids=[key], output=str(tmp_path / "learned"))
        with Image.open(Path(published["output"]) / "images" / f"{key}.png") as pixels:
            assert pixels.tobytes() == generated.tobytes()
        with Image.open(Path(published["output"]) / "masks" / f"{key}.png") as pixels:
            assert pixels.tobytes() == mask.tobytes()



def test_learned_model_choices_follow_worker_checkpoint_selection(tmp_path):
    project = make_fixture(tmp_path / "source")
    store = DataGenStore(project)
    item = store.update_item("결함", class_name="crack")
    valid, quality = uid(), uid()
    checkpoints = [{"id": valid, "val_loss": 0.07}, {"id": quality, "val_loss": 0.15}]
    learned, _ = checkpoint_decision({"checkpoints": checkpoints}, 0.07, valid)
    assert learned["best_value"] == 0.07 and learned["best_val_loss"] == valid
    candidates = [
        ({**learned}, True),
        ({**learned, "best_quality": quality}, True),
        ({"checkpoints": checkpoints, "best_val_loss": None}, False),
        ({**learned, "best_quality": uid()}, False),
        ({"checkpoints": checkpoints, "best_val_loss": 0.07}, False),
    ]
    expected = {}
    for row, available in candidates:
        identifier = uid()
        expected[identifier] = available
        write_json(store.root / "models" / identifier / "manifest.json",
                   {**row, "id": identifier, "item_id": item["id"], "status": "completed"})
    with connection(tmp_path / "engine") as call:
        state = call("learned_generation", {"project_path": ProjectManager.get_active_filepath(project), "action": "state"})
        assert {row["id"]: row["can_generate"] for row in state["models"]} == expected
