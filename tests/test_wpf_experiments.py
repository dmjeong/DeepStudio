"""Real worker protocol, small CPU-only runs, no downloads."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import pytest

from core.project import ProjectManager
from studio_bridge.experiments import manifest
from studio_bridge.experiment_eval import _compare_rows, _components, transition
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
        assert len(saved["test_key"]) == 64
        assert (report.parent / "0" / "source.png").is_file()
        assert all((report.parent / "0" / f"{i}.png").is_file() for i in range(6))
        assert all(len(row["sha256"]) == 64 for row in saved["rows"])
        assert all("unet_lite" in m["label"] for m in saved["models"])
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
            assert evaluated["test_key"] == saved["test_key"]
            assert str(secret) not in Path(name).read_text(encoding="utf-8")
        page = call("training_history", {"project_path": path, "overview": True, "offset": 7})
        assert page["runs"][0]["dataset_key"] and len(page["runs"]) == 1
        # Swap train and test images. No duplicate in the current tree, yet
        # the apparently "new" holdout now includes one original training image.
        a = root / "images" / "train" / "0.png"
        b = root / "images" / "test" / "0.png"
        old_a, old_b = a.read_bytes(), b.read_bytes()
        a.write_bytes(old_b)
        b.write_bytes(old_a)
        job = call("start", {"kind": "experiment_evaluate", "project_path": path, "selected": [base]})
        rejected, _ = wait_for_job(call, job["id"])
        assert rejected["job"]["status"] == "failed" and "과거 학습" in rejected["job"]["error"], rejected["job"]
        a.write_bytes(old_a)
        Image.new("RGB", (64, 48), "#314727").save(b)
        fresh = run("experiment_evaluate", selected=[base])
        info = json.loads(Path(fresh["report"]).read_text(encoding="utf-8"))
        assert info["models"][0]["origin_verified"]
        assert info["test_key"] != saved["test_key"]
        b.write_bytes(old_b)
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


def test_ab_changes_keep_same_class_instances_and_exclusions_separate():
    a = dict(truth="crack", support=3, missing=["crack#1", "crack#2"], fp=0)
    b = dict(truth="crack", support=3, missing=["crack#2", "crack#3"], fp=1)
    c = dict(truth="crack", support=3, missing=[], fp=1)
    rows = [{"image": "lot1/1.png", "models": [a, b, c]},
            {"image": "lot2/1.png", "models": [{"reason": "마스크 없음"}] * 3}]
    _compare_rows(rows, False)
    changes = rows[0]["changes"]
    assert changes[0][1] == "새 미검 · 회복 · 계속 미검 · 과검 증가"
    assert changes[1][0] == "새 미검 · 회복 · 계속 미검 · 과검 감소"
    assert changes[1][2] == "회복 · 과검 수 동일"
    assert changes[2][1] == "새 미검 · 과검 수 동일"
    assert rows[1]["changes"][1][2] == "정답 없음"
    for invalid in ({"reason": "마스크 없음"}, {**b, "support": 1}, {**b, "truth": "fm"}):
        with pytest.raises(ValueError, match="lot1/1"):
            _compare_rows([{**rows[0], "models": [a, invalid]}], False)


def test_interrupted_epoch_restores_real_model_and_rng(tmp_path):
    import torch
    from train.experiment_state import seed_all
    from train.train_builtin import train_builtin

    project = ProjectManager.create_new("재개", "segment", str(tmp_path / "project"), ["crack"])
    _images(Path(project.data.root))
    cfg = dict(model_id="unet_lite", data_root=project.data.root, num_classes=2, input_size=48,
               in_channels=3, num_workers=0, epochs=2, batch_size=2, class_report=True,
               class_names=["background", "crack"], log=lambda _: None)
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        seed_all(129)
        train_builtin(**cfg, output_dir=tmp_path / "whole")
        seed_all(129)
        checkpoint = tmp_path / "paused" / "last.pt"
        train_builtin(**cfg, output_dir=checkpoint.parent, should_stop=checkpoint.is_file)
        assert torch.load(checkpoint, weights_only=True)["epoch"] == 0
        seed_all(722)
        train_builtin(**cfg, output_dir=tmp_path / "resumed", resume=checkpoint)
        full = torch.load(tmp_path / "whole" / "last.pt", weights_only=True)
        resumed = torch.load(tmp_path / "resumed" / "last.pt", weights_only=True)
        assert full["epoch"] == resumed["epoch"] == 1
        for name, param in full["model_state_dict"].items():
            torch.testing.assert_close(param, resumed["model_state_dict"][name], rtol=0, atol=0)
    finally:
        torch.set_num_threads(old_threads)


def test_group_aliases_mandatory_coverage_and_explicit_parent(tmp_path):
    project = ProjectManager.create_new("원본 추적", "segment", str(tmp_path / "p"), ["crack"])
    root = Path(project.data.root)
    _images(root)
    path = root / "experiment_groups.json"

    def save(groups):
        path.write_text(json.dumps(groups), encoding="utf-8")

    save({"train/0.png": {"lot": " Fab-A "}, "test/0.png": {"lot": "fab-a"},
          "val/0.png": {"parent": "train/1.png"}})
    assert set(manifest(project)["overlaps"]) == {"lot", "생성 원본"}
    save({"train/0.png": {"parent": "val/missing.png"}})
    with pytest.raises(ValueError, match="parent"):
        manifest(project)
    groups = {f"{split}/{i}.png": {"lot": split} for split in ("train", "val", "test") for i in (0, 1)}
    save({"required": ["lot"], "groups": groups})
    assert not manifest(project)["overlaps"]
    del groups["test/0.png"]
    save({"required": ["lot"], "groups": groups})
    with pytest.raises(ValueError, match="test/0.png"):
        manifest(project)


def test_diffusion_publication_links_original_to_variant_without_reopening_sources(tmp_path):
    from gen.diffgen.generate import save_batch
    from gen.diffgen.publish import load_batch, publish
    from gen.diffgen.workspace import Workspace
    from webapp.storage import digest
    project = ProjectManager.create_new("합성 원본", "classify", str(tmp_path / "project"), ["ok", "crack"])
    ProjectManager.save(project)
    source = Path(project.data.train_dir) / "ok" / "original.png"
    Image.new("RGB", (24, 32), "#777777").save(source)
    studio = Workspace.for_project(project)
    batch = save_batch(studio.root, {"classes": [], "image_classes": ["ok", "crack"]},
                       [{"image": np.zeros((32, 24, 3), np.uint8), "source": str(source), "image_class": "crack"}])
    child, = publish(batch, project, [load_batch(batch)["items"][0]["id"]], split="val")
    data = manifest(project)
    assert data["overlaps"] == ["생성 원본"] and not data["origin_gaps"]
    row = next(item for item in data["content"]["files"] if item["split"] == "val")
    assert row["source_ids"] == [digest(source)]
    # An independently copied validation project may have lost its generation workspace.
    (batch / "batch.json").rename(batch / "batch.bak")
    key = "val/crack/" + child.name
    assert manifest(project)["origin_gaps"] == [key]
    (Path(project.data.root) / "experiment_groups.json").write_text(json.dumps({
        key: {"parent": "train/ok/original.png"}}), encoding="utf-8")
    assert manifest(project)["overlaps"] == ["생성 원본"]


def test_procedural_publication_source_survives_split_move(tmp_path):
    from gen.project_generation import ProjectGenerationStore
    project = ProjectManager.create_new("검사", "classify", str(tmp_path / "p"), ["ok", "crack"])
    ProjectManager.save(project)
    source = Path(project.data.train_dir) / "ok" / "source.png"
    pixels = np.random.default_rng(4).integers(65, 190, (96, 128, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(source)
    store = ProjectGenerationStore(project)
    result = store.generate([{"class_id": 1, "method": "stain", "count": 1}], source_class="ok", seed=41)
    sample = store.load(result["batch_id"])["samples"][0]
    copy = ProjectManager.load(store.publish(result["batch_id"], [sample["id"]])["project_path"])
    data = manifest(copy)
    assert not data["overlaps"] and not data["origin_gaps"]
    generated = next(r for r in data["content"]["files"] if "generated-" in r["path"])
    assert generated["source_ids"] == [sample["source_sha256"]]
    (Path(copy.data.train_dir) / generated["path"]).rename(Path(copy.data.train_dir) / "crack" / "renamed.png")
    (Path(copy.data.train_dir) / "ok" / source.name).rename(Path(copy.data.test_dir) / "ok" / "moved.png")
    assert manifest(copy)["overlaps"] == ["생성 원본"]


def test_new_holdout_cannot_drop_historical_lot_requirement_or_change_journal(tmp_path, monkeypatch):
    from studio_bridge import experiment_eval
    from studio_bridge.experiments import fingerprint
    archive = tmp_path / "inputs.json"
    before = {"required": ["lot"], "files": [{"type": "image", "split": "val", "sha256": "x",
                                              "group": {"lot": "A1"}}]}
    archive.write_text(json.dumps(before), encoding="utf-8")
    monkeypatch.setattr(experiment_eval, "analysis_history", lambda project: ([], {("job", "run"): tmp_path}, []))
    selected = [(None, {"job_id": "job", "run_id": "run"}, {"dataset_key": fingerprint(before)})]
    verify = experiment_eval._verify_holdout
    with pytest.raises(ValueError, match="필수 그룹 lot"):
        verify(None, selected, "changed", [{"sha256": "y"}])
    with pytest.raises(ValueError, match="겹칩니다"):
        verify(None, selected, "changed", [{"sha256": "y", "group": {"lot": "a1"}}])
    verify(None, selected, "changed", [{"sha256": "y", "group": {"lot": "b1"}}])
    archive.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="해시"):
        verify(None, selected, "changed", [{"sha256": "y", "group": {"lot": "b1"}}])
