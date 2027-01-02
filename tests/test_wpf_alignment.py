"""Fixed-scale alignment, actual worker, RF-DETR update and CPU deployments."""
import csv
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from runtime.point_alignment import FORMAT, alignment, decode
from tests.test_studio_bridge import connection, wait_for_job


POINTS = np.array([[22, 18], [159, 18], [159, 115], [22, 115], [70, 36]], float)


def make_data(base):
    entries = []
    for i, split in enumerate(("train", "train", "val", "test")):
        a = np.random.default_rng(11 + i).integers(38, 51, (192, 224, 3), dtype=np.uint8)
        a[13:122, 17+i:165+i] = [145, 174, 154]
        p = POINTS + [i, 0]
        for x, y in p.astype(int):
            a[y-3:y+3, x-3:x+3] = 248
        name = f"칩 {i}.png"
        Image.fromarray(a).save(base / name)
        entries.append(dict(file=name, split=split, points=p.tolist()))
    dataset = base / "alignment.json"
    dataset.write_text(json.dumps(dict(version=1, count=5, reference=entries[0]["file"], items=entries)))
    return dataset


@pytest.mark.parametrize("angle", [-17, 0, 23])
def test_rigid_transform_uses_reference_center_and_excludes_a_bad_mark(angle):
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    xy = (POINTS - POINTS.mean(0)) @ np.array([[c, s], [-s, c]]) + POINTS.mean(0) + [2, -3]
    measured = xy.copy()
    measured[1] += [34, -7]
    pose = alignment(POINTS, measured, np.ones(5, bool), .1)
    assert pose["inliers"] == [True, False, True, True, True]
    assert [pose["dx"], pose["dy"], pose["angle"]] == pytest.approx([2, -3, angle])
    np.testing.assert_allclose(np.c_[xy, np.ones(5)] @ np.asarray(pose["inverse"]).T, POINTS, atol=1e-8)
    assert alignment(POINTS, measured, [True, True, True, False, True], .1) is None
    assert alignment(POINTS, POINTS * 2, [True] * 5, .1) is None


def test_low_score_and_malformed_predictions_never_apply_correction():
    cfg = dict(format=FORMAT, task="keypoint", width=192, height=144, reference=POINTS.tolist(),
               input_size=144, score=.5, tolerance=2)
    y = np.zeros((1, 100, 16))
    y[0, 20, 1:] = np.c_[POINTS / [192, 144], np.ones(5)].ravel()
    y[0, 20, 0] = .4
    assert decode(y, cfg)["pose"] is None
    y[0, 20, 0] = .9
    assert decode(y, cfg)["pose"]["rmse"] < 1e-8
    y[0, 20, [3, 6]] = .3
    assert decode(y, cfg)["pose"] is None
    y[0, 20, 2] = np.nan
    with pytest.raises(ValueError):
        decode(y, cfg)


def test_split_isolation_and_reference(tmp_path):
    from train.train_alignment import annotation_id, examples
    manifest = make_data(tmp_path)
    rows, ref, _ = examples(manifest, ("train", "val"))
    identity = annotation_id(rows, ref)
    rows["val"][0][1][0, 0] += 1
    assert annotation_id(rows, ref) != identity
    data = json.loads(manifest.read_text())
    data["reference"] = data["items"][2]["file"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Train"):
        examples(manifest, ("train", "val"))
    data["reference"] = data["items"][0]["file"]
    data["items"][2]["file"] = data["reference"]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="중복"):
        examples(manifest, ("train", "val"))


def test_real_alignment_bridge_cpu_export_and_test(tmp_path):
    from export.model_crypto import create_key
    dataset = make_data(tmp_path)
    key = tmp_path / "a.key"
    create_key(key)
    common = dict(kind="alignment_job", manifest=str(dataset), threads=2, score=.5, tolerance=3,
                  image=str(tmp_path / "칩 3.png"))
    with connection(tmp_path / "state") as call:
        def run(action, **extra):
            started = call("start", {**common, "action": action, **extra})
            done, _ = wait_for_job(call, started["id"])
            assert done["job"]["status"] == "completed", (done["job"], str(done.get("console"))[-800:])
            return done["job"]["output"]

        trained = run("train", device="cpu", epochs=1, size=144, batch=2, lr=.0001,
                      pretrained=False, freeze=False)
        pt = trained["model"]
        assert Path(pt).is_file() and Path(pt).parent.parent == tmp_path / "alignment-runs"
        expected = run("infer", model=pt)
        saved = run("export", model=pt, key=str(key), int8=True)
        folder = Path(saved["folder"])
        assert sorted(p.name for p in folder.iterdir()) == ["fp32.dvsenc", "int8_conv.dvsenc"]
        assert saved["comparisons"][0]["max_delta_px"] < .25
        assert saved["comparisons"][1]["precision"] == "int8_conv"
        from export.model_crypto import load_package, read_key
        from models.builtin_assets import file_sha256
        cfg, _ = load_package(Path(saved["model"]), read_key(key))
        assert file_sha256(tmp_path / "칩 2.png") in cfg["training_hashes"]
        del _
        actual = run("infer", model=saved["model"], key=str(key))
        np.testing.assert_allclose(actual["points"], expected["points"], atol=.25)
        test = run("test", model=str(folder / "int8_conv.dvsenc"), key=str(key))
        with (Path(test["folder"]) / "test.csv").open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        assert len(records) == 5 and {r["image"] for r in records} == {"칩 3.png"}

        # Hand the actual bridge export to the v141 example on the same temporary CI runner.
        if location := os.environ.get("DVS_ALIGNMENT_SMOKE"):
            stage = Path(location)
            stage.mkdir(parents=True, exist_ok=False)
            with Image.open(tmp_path / "칩 3.png") as frame:
                mono = frame.convert("L")
                mono.save(tmp_path / "mono.png")
                (stage / "roi.bw8").write_bytes(mono.tobytes())
            sample = call("start", {**common, "image": str(tmp_path / "mono.png"), "action": "infer",
                                    "model": saved["model"], "key": str(key)})
            done, _ = wait_for_job(call, sample["id"])
            assert done["job"]["status"] == "completed"
            (stage / "expected.json").write_text(json.dumps(done["job"]["output"]), encoding="utf-8")
            shutil.copyfile(saved["model"], stage / "fp32.dvsenc")
            shutil.copyfile(key, stage / "model.key")
