"""Real worker protocol, small CPU-only runs, no downloads."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import pytest

from core.project import ProjectManager
from studio_bridge.experiments import manifest
from studio_bridge.experiment_eval import _components, transition
from tests.test_studio_bridge import connection, wait_for_job


def _images(root):
    for j, split in enumerate(("train", "val", "test")):
        for i in range(2):
            image = np.full((48, 64, 3), j * 20 + i * 5, np.uint8)
            labels = np.zeros(image.shape[:2], np.uint8)
            if not (i and j == 2):
                labels[8:12, 10:24] = 1
                image[labels == 1] = 180
            Image.fromarray(image).save(root / "images" / split / f"{i}.png")
            Image.fromarray(labels).save(root / "masks" / split / f"{i}.png")


def test_identity_masks_groups_and_splits(tmp_path):
    project = ProjectManager.create_new("감사", "segment", str(tmp_path / "p"), ["crack"])
    root = Path(project.data.root)
    _images(root)
    baseline = manifest(project)
    assert baseline["overlaps"] == []
    assert baseline["counts"] == {"train": 2, "val": 2, "test": 2}
    target = root / "masks" / "val" / "0.png"
    target.write_bytes(b"target changed")
    assert manifest(project)["dataset_key"] != baseline["dataset_key"]
    (root / "experiment_groups.json").write_text(json.dumps(
        {"val/0.png": {"part": "42"}, "test/1.png": {"part": "42"}}), encoding="utf-8")
    assert manifest(project)["overlaps"] == ["part"]


def test_real_paired_runs_and_reevaluation(tmp_path):
    with connection(tmp_path / "state") as call:
        opened = call("project_create", {"name": "실험 검증", "task": "segment",
                      "path": str(tmp_path / "프로젝트"), "class_names": ["background", "crack"]})
        path = opened["project"]["filepath"]
        root = Path(opened["project"]["data"]["root"])
        _images(root)
        def run(kind, **kw):
            job = call("start", {"kind": kind, "project_path": path, "threads": 1, **kw})
            result, _ = wait_for_job(call, job["id"])
            assert result["job"]["status"] == "completed", result.get("console", result["job"])
            return result["job"]["output"]
        def key(record):
            return {"job_id": record["config_snapshot"]["job_id"], "run_id": record["run_id"]}
        first = run("train", options={"model_id": "unet_lite", "training_mode": "builtin_scratch",
                        "device": "cpu", "epochs": 1, "batch_size": 2, "input_size": 48, "use_amp": False})["runs"][0]
        base = key(first)
        clone = run("train", replay={"action": "clone", "source": base})["runs"][0]
        def initial(row):
            return row["config_snapshot"]["training"]["initial_state_sha256"]
        assert initial(clone) == initial(first)
        results = []
        for seed in (17, 29, 43):
            for loss in ("ce", "ce_dice"):
                recipe = {"action": "loss", "seed": seed, "loss": loss, "source": base, "group": "g"}
                record = run("train", replay=recipe)["runs"][0]
                assert record["config_snapshot"]["experiment"]["seed"] == seed
                assert record["config_snapshot"]["requested_config"]["training"]["segmentation_loss"] == loss
                results.append(record)
            assert initial(results[-1]) == initial(results[-2])
        assert len(set(map(initial, results))) == 3
        previous = Path(path).read_bytes()
        report = Path(run("experiment_evaluate", selected=list(map(key, results)))["report"])
        saved = json.loads(report.read_text(encoding="utf-8"))
        assert len(saved["pairs"]) == 3 and "CE+Dice" in saved["paired_summary"]
        assert saved["rows"][0]["changes"][0][1] == saved["rows"][0]["models"][1]["change"]
        assert len(saved["models"]) == 6 and saved["models"][0]["evaluated"] == 2
        assert saved["rows"][0]["models"][1]["change"]
        assert (report.parent / "0" / "target.png").is_file()
        assert Path(path).read_bytes() == previous
        common = {"weights": first["checkpoint_path"], "precision": "float32", "opset": 17}
        clear = tmp_path / "검사 1.onnx"
        run("export", **common, output=str(clear))
        package, secret = tmp_path / "검사 2.dvsenc", tmp_path / "시험.key"
        call("key_create", {"path": str(secret)})
        run("export", **common, output=str(package), encryption_key_path=str(secret))
        for target, key_file in ((clear, None), (clear.with_suffix(".json"), None), (package, str(secret))):
            name = run("experiment_evaluate", selected=[base], deployment=str(target), key_path=key_file)["report"]
            evaluated = json.loads(Path(name).read_text(encoding="utf-8"))
            assert evaluated["models"][1]["evaluated"] == 2
            assert evaluated["models"][1]["name"] == target.name
            assert str(secret) not in Path(name).read_text(encoding="utf-8")
        page = call("training_history", {"project_path": path, "overview": True, "offset": 7})
        assert page["runs"][0]["dataset_key"] and len(page["runs"]) == 1
        (root / "masks" / "val" / "0.png").unlink()
        job = call("start", {"kind": "train", "project_path": path, "replay": {"source": base, "action": "clone"}})
        failed, _ = wait_for_job(call, job["id"])
        assert failed["job"]["status"] == "failed" and "변경" in failed["job"]["error"]


def test_recovery_and_new_miss_are_not_cancelled():
    target = np.array([[1, 0, 1], [0, 0, 0], [255, 0, 0]], dtype=np.uint8)
    pred = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=np.uint8)
    assert _components(target, pred, ["background", "crack"]) == (["crack#1"], 1, 2)
    result = transition({"missing": ["crack#1"], "fp": 0}, {"missing": ["crack#2"], "fp": 1})
    assert result == "새 미검 · 회복 · 과검 증가"
