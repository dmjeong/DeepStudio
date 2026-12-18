"""Exercise the native rule augmentation commands on actual images."""
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from core.project import ProjectManager
from tests.test_studio_bridge import RemoteError, connection, wait_for_job


def test_native_rules_save_generate_review_and_publish_existing_pixels(tmp_path):
    path = ProjectManager.save(ProjectManager.create_new("rules", "classify", str(tmp_path / "rules"), ["good", "bad"]))
    other = ProjectManager.save(ProjectManager.create_new("other", "classify", str(tmp_path / "other"), ["good", "bad"]))
    normal = tmp_path / "normal"
    normal.mkdir()
    base = np.full((96, 128), 130, np.uint8)
    Image.fromarray(base).save(normal / "input.png")
    roi = np.ones_like(base) * 255
    roi[:, :16] = 0
    roi_file = tmp_path / "ROI.png"
    Image.fromarray(roi).save(roi_file)
    out = tmp_path / "approved"

    with connection(tmp_path / "state") as call:
        def read(action, **values):
            return call("rule_generation", {"project_path": path, "action": action, **values})

        def job(kind, **options):
            ticket = call("start", {"project_path": path, "kind": kind, **options})
            reply, _ = wait_for_job(call, ticket["id"])
            assert reply["job"]["status"] == "completed", reply
            return reply["job"]

        initial = read("state")
        assert {row["id"] for row in initial["types"]} == {"scratch", "stain", "cutout", "noise", "texture", "elastic", "color"}
        settings = initial["settings"]
        settings.update(folder=str(normal), output=str(out), roi=str(roi_file), per_image=2)
        saved = read("save", settings=settings, project_digest=initial["project_digest"])
        assert ProjectManager.load(path).defect_generation["roi"] == str(roi_file)
        assert saved["project_digest"] != initial["project_digest"]

        generated = job("defects", **settings, preview=True)
        assert read("state")["jobs"][0]["id"] == generated["id"]
        page = read("candidates", job_id=generated["id"], offset=0)
        assert page["count"] == 1
        [candidate] = page["items"]
        assert Path(candidate["mask"]).exists()
        with Image.open(candidate["image"]) as image:
            synthesized = np.array(image)
        assert np.array_equal(synthesized[roi == 0], base[roi == 0])
        assert np.any(synthesized[roi != 0] != base[roi != 0])
        with pytest.raises(RemoteError, match="속하지 않습니다"):
            call("rule_generation", {"project_path": other, "action": "candidates", "job_id": generated["id"]})

        published = job("defect_publish", source_job=generated["id"], sample_ids=[candidate["id"]], output=str(out))
        published_dir = Path(published["output"]["output_dir"])
        assert published["output"]["saved"] == 1 and (published_dir / "manifest.json").is_file()
        again = job("defect_publish", source_job=generated["id"], sample_ids=[candidate["id"]], output=str(out))
        assert again["output"]["reused"] and Path(again["output"]["output_dir"]) == published_dir
