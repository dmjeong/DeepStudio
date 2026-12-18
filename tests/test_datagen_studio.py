"""신규 Data Gen: 어떤 이미지든 학습 → 유사 이미지 · 지정 영역 불량 → 작업 종류별 프로젝트 반영.

    작업 공간   폴더/프로젝트(분류·탐지·분할·이상검출) 가져오기, 자유 이름 불량 클래스, 라벨 저장
    샘플러      불량 패치는 그 불량을, 정상 채우기는 불량을 피한 영역을 생성 대상으로
    생성        유지 영역 픽셀은 원본과 완전히 같고, 결과 크기 = 입력 크기 (창보다 작은 이미지 포함)
    끝까지      작은 모델 학습 → 유사·불량 생성 → 묶음 저장 → 분할/탐지/분류/이상검출 프로젝트에 추가
"""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gui"), str(ROOT / "python")]
torch = pytest.importorskip("torch")

TINY = {"patch": 32, "base": 8, "mults": [1, 2], "steps": 6, "batch": 4, "val_every": 3, "val_patches": 4,
        "device": "cpu", "lr": 1e-3}


def _images(folder, count=3, size=(72, 48), defect=True):
    folder.mkdir(parents=True, exist_ok=True)
    masks = []
    for i in range(count):
        image = np.full((size[1], size[0]), 100 + i, np.uint8)
        mask = np.zeros((size[1], size[0]), np.uint8)
        if defect:
            cv2.circle(image, (20 + i, 20), 4, 230, -1)
            cv2.circle(mask, (20 + i, 20), 4, 1, -1)
            cv2.line(image, (40, 30), (60, 34), 20, 1)
            cv2.line(mask, (40, 30), (60, 34), 2, 1)
        cv2.imwrite(str(folder / f"{i}.png"), image)
        masks.append(mask)
    return masks


def _workspace(tmp_path, labeled=True):
    from gen.diffgen.workspace import Workspace
    ws = Workspace(tmp_path / "ws")
    ws.set_classes(["spot", "crack"])
    masks = _images(tmp_path / "train", defect=labeled)
    ws.add_folder(tmp_path / "train")
    _images(tmp_path / "val", count=1, defect=False)
    ws.add_folder(tmp_path / "val", split="val")
    if labeled:
        for path, mask in zip(sorted((tmp_path / "train").glob("*.png")), masks):
            ws.save_label(ws._id(path), mask)
    return ws


# ── 작업 공간 ──────────────────────────────────────────────
def test_workspace_classes_labels_and_splits(tmp_path):
    from gen.diffgen.workspace import Workspace
    ws = _workspace(tmp_path)
    assert ws.summary() == {"images": 4, "train": 3, "val": 1, "labeled": 3, "classes": 2, "image_classes": 0}
    with pytest.raises(ValueError, match="순서·이름"):
        ws.set_classes(["crack", "spot"])                       # 기존 번호를 바꾸는 변경 금지
    assert ws.add_class("찍힘") == 3 and ws.add_class("spot") == 1
    with pytest.raises(ValueError, match="등록되지 않은"):
        ws.save_label(ws.images[0]["id"], np.full((48, 72), 9, np.uint8))
    ws.save_label(ws.images[0]["id"], np.zeros((48, 72), np.uint8))   # 전부 0 = 라벨 삭제
    assert Workspace(ws.root).images[0]["mask"] is None
    assert ws.add_folder(tmp_path / "train") == 0                      # 중복 등록 없음


@pytest.mark.parametrize("task", ["segment", "detect", "classify", "anomaly"])
def test_import_project_of_any_task(tmp_path, task):
    from core.project import ProjectManager
    from gen.diffgen.workspace import Workspace
    names = {"segment": ["background", "scratch"], "detect": ["scratch"], "classify": ["ok", "ng"],
             "anomaly": []}[task]
    project = ProjectManager.create_new("p", task, str(tmp_path / "p"), names or None)
    root = Path(project.data.root)
    image = np.full((40, 60), 90, np.uint8)
    if task == "segment":
        cv2.imwrite(str(root / "images/train/a.png"), image)
        mask = np.zeros((40, 60), np.uint8)
        mask[10:15, 10:20] = 1
        cv2.imwrite(str(root / "masks/train/a.png"), mask)
    elif task == "detect":
        cv2.imwrite(str(root / "images/train/a.png"), image)
        (root / "labels/train/a.txt").write_text("0 0.25 0.3 0.2 0.15\n", encoding="utf-8")
    elif task == "classify":
        for cls in ("ok", "ng"):
            cv2.imwrite(str(root / "train" / cls / "a.png"), image)
    else:
        cv2.imwrite(str(root / "train/good/a.png"), image)
        cv2.imwrite(str(root / "test/defect/b.png"), image)
    ws = Workspace.for_project(project)
    added = ws.import_project(project)
    if task in ("segment", "detect"):
        assert added == 1 and ws.classes == ["scratch"] and ws.summary()["labeled"] == 1
        label = ws.read_label(ws.images[0])
        assert set(np.unique(label)) == {0, 1} and label[12, 14] == 1
    elif task == "classify":
        assert added == 2 and sorted(ws.image_classes) == ["ng", "ok"]
    else:
        assert added == 2 and sorted(ws.image_classes) == ["defect", "good"]


def test_import_nested_masks_preserves_class_indices_and_ignore_pixels(tmp_path):
    from core.project import ProjectManager
    from gen.diffgen.workspace import Workspace

    project = ProjectManager.create_new("p", "segment", str(tmp_path / "p"), ["spot", "crack"])
    root = Path(project.data.root)
    workspace = Workspace.for_project(project)
    workspace.set_classes(["crack", "spot"])  # Class IDs differ between the two workspaces.
    expected = {}
    for i, extension in enumerate(("tif", "TIFF", "bmp", "png")):
        relative = Path(f"lot-{i}") / "same.name.png"
        path = root / "images/val" / relative
        mask_path = root / "masks/val" / relative.with_suffix("." + extension)
        path.parent.mkdir()
        mask_path.parent.mkdir()
        Image.new("L", (12, 8), 120).save(path)
        pixels = np.zeros((8, 12), np.uint8)
        pixels[1 + i, :3] = [1, 2, 255]
        mask = Image.fromarray(pixels.astype(np.uint16) if i == 0 else pixels)
        if extension == "png":
            mask.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0] + [0] * (768 - 9))
        mask.save(mask_path)
        pixels[1 + i, :3] = [2, 1, 255]
        expected[str(path.resolve())] = pixels

    assert workspace.import_project(project) == 4
    assert workspace.summary()["labeled"] == 4
    for entry in workspace.images:
        assert entry["split"] == "val"
        np.testing.assert_array_equal(workspace.read_label(entry), expected[entry["path"]])


@pytest.mark.parametrize(("fault", "message"), [
    ("duplicate", "이름 중복"), ("size", "크기 불일치"), ("class", "클래스 범위"),
    ("orphan", "대응하는 이미지 누락"), ("polygon", "폴리곤 라벨만"),
])
def test_invalid_project_masks_cannot_be_imported_as_background(tmp_path, fault, message):
    from core.project import ProjectManager
    from gen.diffgen.workspace import Workspace

    project = ProjectManager.create_new("p", "segment", str(tmp_path / "p"), ["spot"])
    root = Path(project.data.root)
    Image.new("L", (12, 8)).save(root / "images/train/a.png")
    mask = root / "masks/train/a.tiff"
    if fault == "polygon":
        (root / "labels/train/a.txt").write_text("1 0 0 1 0 1 1\n")
    else:
        if fault == "duplicate":
            Image.new("L", (12, 8), 1).save(mask.with_suffix(".png"))
        if fault == "orphan":
            mask = mask.with_stem("old")
        Image.new("L", (6, 8) if fault == "size" else (12, 8), 2 if fault == "class" else 1).save(mask)
    workspace = Workspace.for_project(project)
    with pytest.raises(ValueError, match=message):
        workspace.import_project(project)
    assert not Workspace.for_project(project).images


def test_failed_mask_import_can_be_retried_without_overwriting_existing_labels(tmp_path):
    from core.project import ProjectManager
    from gen.diffgen.workspace import Workspace

    project = ProjectManager.create_new("p", "segment", str(tmp_path / "p"), ["spot", "crack"])
    root = Path(project.data.root)
    workspace = Workspace.for_project(project)
    Image.new("L", (12, 8)).save(root / "images/train/old.png")
    Image.new("L", (12, 8), 1).save(root / "masks/train/old.png")
    assert workspace.import_project(project) == 1
    original = workspace.label_path(workspace.images[0])
    before = original.read_bytes()
    for split, index in (("train", 2), ("val", 3)):
        Image.new("L", (12, 8)).save(root / f"images/{split}/new.png")
        Image.new("L", (12, 8), index).save(root / f"masks/{split}/new.tiff")
    with pytest.raises(ValueError, match="클래스 범위"):
        workspace.import_project(project)
    assert list(original.parent.iterdir()) == [original] and original.read_bytes() == before
    assert workspace.classes == ["spot"] and workspace.images == Workspace.for_project(project).images
    Image.new("L", (12, 8), 2).save(root / "masks/val/new.tiff")
    assert workspace.import_project(project) == 2
    assert workspace.summary()["labeled"] == 3
    original.unlink()
    with pytest.raises(ValueError, match="등록된 라벨 파일"):
        workspace.read_label(workspace.images[0], (8, 12))


# ── 샘플러 ─────────────────────────────────────────────────
def test_samples_target_the_defect_or_avoid_it(tmp_path):
    from gen.diffgen.data import PatchSamples
    ws = _workspace(tmp_path)
    data = PatchSamples(ws, [e for e in ws.images if e["split"] == "train"], patch=32, channels=1, samples=200,
                        dilation=2, seed=0, fixed=True)
    seen = set()
    for i in range(200):
        s = data[i]
        assert s["x0"].shape == (1, 32, 32) and s["mask"].shape == (1, 32, 32)
        assert torch.equal(s["known"], s["x0"] * (1 - s["mask"]))
        if s["whole"]:
            assert s["mask"].min() == 1 and s["region"] == 3          # 전체 생성: 영역 조건 없음
            seen.add("whole")
        elif s["region"] in (1, 2):
            pixels = s["x0"][0][s["mask"][0] > 0]                      # 불량 영역 안에 그 불량 픽셀이 있다
            assert (pixels > 0.5).any() if s["region"] == 1 else (pixels < -0.5).any()
            seen.add("defect")
        else:
            seen.add("normal")
    assert seen == {"whole", "defect", "normal"}


# ── 생성 (작은 무작위 모델로 계약만) ─────────────────────────
def test_defect_generation_keeps_every_pixel_outside_the_region(tmp_path):
    from gen.diffgen.generate import Generator
    from gen.diffgen.unet import GenUNet
    model = GenUNet(channels=1, base=8, mults=(1, 2), region_classes=2).eval()
    meta = {"patch": 32, "channels": 1, "classes": ["spot", "crack"], "image_classes": [], "dilation": 2,
            "shapes": []}
    gen = Generator(model, meta, torch.device("cpu"))
    image = (np.random.default_rng(0).integers(60, 160, (50, 90))).astype(np.uint8)
    request = np.zeros_like(image)
    request[20:24, 40:50] = 1
    result, label = gen.defects(image, [(request, "crack")], steps=3, label_mode="request")
    region = cv2.dilate(request, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    assert result.shape == image.shape and np.array_equal(result[region == 0], image[region == 0])
    assert set(np.unique(label)) == {0, 2} and np.array_equal(label > 0, request > 0)
    tiny = image[:20, :25]                                     # 창(32)보다 작은 이미지
    small, _ = gen.defects(tiny, [(np.pad(np.ones((4, 4), np.uint8), ((8, 8), (10, 11))), "spot")], steps=2)
    assert small.shape == tiny.shape
    assert gen.similar(size=(40, 33), steps=2).shape == (33, 40)
    assert gen.similar(reference=image, strength=0.3, steps=2).shape == image.shape
    with pytest.raises(ValueError, match="자동 배치"):
        gen.auto_requests(image.shape, 1)


def test_refine_label_keeps_changed_pixels_near_the_request():
    from gen.diffgen.generate import refine_label
    before = np.full((40, 40), 100, np.uint8)
    after = before.copy()
    after[18:22, 10:30] = 30                                   # 실제로 그려진 선
    region = np.zeros_like(before)
    region[14:26, 6:34] = 1
    request = np.zeros_like(before)
    request[19:21, 8:32] = 1
    label = refine_label(before, after, region, request)
    assert label[20, 20] == 1 and label[15, 20] == 0
    assert np.array_equal(refine_label(before, before, region, request), request)   # 변화 없으면 요청 모양


# ── 끝까지: 학습 → 생성 → 프로젝트 반영 ──────────────────────
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from gen.diffgen.train import train
    tmp = tmp_path_factory.mktemp("dg")
    ws = _workspace(tmp)
    best = train(ws, ws.root / "runs" / "r", TINY, log=lambda _m: None)
    return ws, best


def test_training_saves_best_last_and_resumes(trained):
    from gen.diffgen.train import train
    ws, best = trained
    state = torch.load(best, map_location="cpu", weights_only=False)
    meta = state["meta"]
    assert meta["classes"] == ["spot", "crack"] and meta["channels"] == 1 and meta["patch"] == 32
    assert len(meta["shapes"]) >= 6 and np.isfinite(meta["best_val_loss"])
    assert (best.parent / "last.pt").is_file() and json.loads((best.parent / "summary.json").read_text())["step"] == 6
    logs = []
    train(ws, best.parent, {**TINY, "steps": 8, "resume": True}, log=logs.append)
    assert any("이어학습: 6 step" in line for line in logs)


def test_generation_batch_and_publish_to_every_task(trained, tmp_path):
    from core.project import ProjectManager
    from gen.diffgen.generate import run_generation
    from gen.diffgen.publish import load_batch, publish, set_status
    ws, best = trained
    bases = [e["path"] for e in ws.images if e["split"] == "val"]
    out = run_generation(ws, str(best), {"mode": "defect", "count": 2, "bases": bases, "per_image": 2,
                                         "steps": 2, "seed": 3, "device": "cpu"}, log=lambda _m: None)
    folder = Path(out["batch"])
    batch = load_batch(folder)
    assert out["count"] == 2 and batch["classes"] == ["spot", "crack"]
    for item in batch["items"]:
        assert (folder / item["image"]).is_file() and item["defects"]
        rows = (folder / item["label"]).read_text().split()
        assert len(rows) == 5 * len(item["defects"])
    similar = run_generation(ws, str(best), {"mode": "similar", "count": 1, "size": [40, 40], "steps": 2,
                                             "device": "cpu"}, log=lambda _m: None)
    assert load_batch(similar["batch"])["items"][0]["mode"] == "from_noise"
    ids = [item["id"] for item in batch["items"]]
    set_status(folder, ids, "approved")
    names = sorted({d["class_name"] for item in batch["items"] for d in item["defects"]})

    seg = ProjectManager.create_new("s", "segment", str(tmp_path / "s"), ["background", "x"])
    with pytest.raises(ValueError, match="프로젝트에 없는 클래스"):
        publish(folder, seg, ids)                                   # 이름이 없으면 아무것도 쓰지 않는다
    assert not list((Path(seg.data.root) / "images/train").glob("dg_*"))
    seg.data.class_names = ["background", "x", *names]
    written = publish(folder, seg, ids)
    mask = cv2.imread(str([p for p in written if "masks" in str(p)][0]), cv2.IMREAD_UNCHANGED)
    assert set(np.unique(mask)) - {0} <= {2, 3}                      # 프로젝트 클래스 번호로 바뀜
    with pytest.raises(ValueError, match="이미 이 프로젝트에 추가"):
        publish(folder, seg, ids, split="val")                      # 같은 항목을 학습·검증 양쪽에 넣지 않는다

    det = ProjectManager.create_new("d", "detect", str(tmp_path / "d"), list(reversed(names)))
    written = publish(folder, det, ids)
    label = [p for p in written if p.suffix == ".txt"][0].read_text().split("\n")[0].split()
    assert len(label) == 5 and 0 <= int(label[0]) < len(names)

    cls = ProjectManager.create_new("c", "classify", str(tmp_path / "c"), names)
    written = publish(folder, cls, ids)
    assert all(p.parent.name in names for p in written)

    ano = ProjectManager.create_new("a", "anomaly", str(tmp_path / "a"))
    written = publish(folder, ano, ids)
    assert all(p.parent.name == "defect" for p in written)


def test_worker_operations_run_training_and_generation(trained, tmp_path, monkeypatch):
    import webapp.worker as worker
    from core.project import ProjectManager
    from gen.diffgen.workspace import Workspace
    from webapp.storage import project_view
    ws, _best = trained
    project = ProjectManager.create_new("w", "segment", str(tmp_path / "w"), ["background", "spot"])
    target = Workspace.for_project(project)
    target.set_classes(["spot", "crack"])
    for entry in ws.images:
        target.add_images([entry["path"]], split=entry["split"])
        if entry.get("mask"):
            target.save_label(target._id(entry["path"]), ws.read_label(entry))
    events = []
    context = SimpleNamespace(emit=lambda e, a: events.append((e, a)), cancelled=lambda: False)
    result = worker.gen_studio_train(context, {"project": project_view(project), "run": "r1",
                                               "settings": TINY, "threads": 1})
    assert result["status"] == "completed" and Path(result["output"]["best"]).is_file()
    assert any(e == "progress_updated" and a == [6, 6] for e, a in events)
    result = worker.gen_studio_generate(context, {"project": project_view(project), "model": result["output"]["best"],
                                                  "request": {"mode": "similar", "count": 1, "size": [32, 32],
                                                              "steps": 2, "device": "cpu"}, "threads": 1})
    assert result["status"] == "completed" and result["output"]["count"] == 1
    stopped = SimpleNamespace(emit=lambda e, a: None, cancelled=lambda: True)
    assert worker.gen_studio_train(stopped, {"project": project_view(project), "run": "r2", "settings": TINY,
                                             "threads": 1})["status"] == "cancelled"


# ── 화면 ───────────────────────────────────────────────────
def test_native_bridge_runs_data_gen_from_import_through_publish(tmp_path):
    import base64
    from core.project import ProjectManager
    from dataset.loaders import SegmentationDataset
    from tests.test_studio_bridge import connection, wait_for_job

    project = ProjectManager.create_new("ui", "segment", str(tmp_path / "ui"), ["background", "spot", "crack"])
    project_path = ProjectManager.save(project)
    base = tmp_path / "source" / "images" / "train"
    masks = _images(base, count=2)
    source_masks = tmp_path / "source" / "masks" / "train"
    source_masks.mkdir(parents=True)
    for i, mask in enumerate(masks):
        mask[0, 0] = 255
        Image.fromarray(mask).save(source_masks / f"{i}.tiff")
    target = np.zeros_like(masks[0])
    target[9:14, 8:14] = 1

    with connection(tmp_path / "bridge") as call:
        assert "diffgen_page" in call("hello")["commands"]

        def state(action, **fields):
            return call("diffgen_page", {"project_path": project_path, "action": action, **fields})

        def job(kind, **fields):
            launched = call("start", {"project_path": project_path, "kind": kind, **fields})
            result, _ = wait_for_job(call, launched["id"])
            assert result["job"]["status"] == "completed", result
            return result["job"]["output"]

        def manage(operation, **fields):
            return job("gen_studio_manage", operation=operation, **fields)

        job("dataset_edit", edit={"action": "import", "paths": [str(p) for p in sorted(base.glob("*.png"))],
                                  "target_split": "train"})
        # Edit one TIFF in the WPF mask editor. The other must work without a PNG conversion.
        request = {"project_path": project_path, "split": "train", "path": str(Path(project.data.train_dir) / "1.png")}
        opened = call("mask_open", request)
        assert opened["indices_b64"] == base64.b64encode(masks[1].tobytes()).decode("ascii")
        masks[1][2:5, 3:6] = 2
        edited = base64.b64encode(masks[1].tobytes()).decode("ascii")
        saved = call("mask_save", {**request, "revision": opened["revision"], "indices_b64": edited})
        assert Path(saved["mask_path"]).suffix == ".png" and not Path(opened["mask_path"]).exists()
        assert call("mask_open", request)["indices_b64"] == edited
        training = SegmentationDataset(project.data.train_dir, str(Path(project.data.root) / "masks/train"),
                                       input_size=masks[0].shape, is_train=False, num_classes=3)
        assert [Path(mask).suffix for _, mask in training.pairs] == [".tiff", ".png"]
        for i, expected in enumerate(masks):
            np.testing.assert_array_equal(training[i][1].numpy(), expected)

        assert manage("add_class", name="spot")["id"] == 1
        assert manage("add_class", name="crack")["id"] == 2
        assert manage("import")["count"] == 2
        entry, other = state("state")["images"]
        encoded = base64.b64encode(masks[0].tobytes()).decode("ascii")
        assert state("label", image_id=entry["id"])["indices_b64"] == encoded
        assert state("label", image_id=other["id"])["indices_b64"] == edited
        masks[0][25:28, 1:4] = 2
        encoded = base64.b64encode(masks[0].tobytes()).decode("ascii")
        manage("save_label", image_id=entry["id"], indices_b64=encoded)
        assert state("label", image_id=entry["id"])["indices_b64"] == encoded
        trained = job("gen_studio_train", run="ui_run", settings=TINY, threads=1)
        assert Path(trained["best"]).is_file() and "best" in state("state")["runs"]["ui_run"]
        generated = job("gen_studio_generate", run="ui_run", threads=1, request={
            "mode": "defect", "steps": 2, "device": "cpu", "label_mode": "requested",
            "drawn": {"base": entry["path"],
                      "indices_b64": base64.b64encode(target.tobytes()).decode("ascii")},
        })
        batch = Path(generated["batch"]).name
        [sample] = state("batch", batch=batch)["items"]
        mask = cv2.imread(sample["mask"], cv2.IMREAD_UNCHANGED)
        assert np.array_equal(mask[masks[0] > 0], masks[0][masks[0] > 0])
        assert np.all(mask[target > 0] == 1)
        manage("review", batch=batch, ids=[sample["id"]], status="approved")
        written = manage("publish", batch=batch, ids=[sample["id"]], split="val")["paths"]
        assert len(written) == 2 and all(Path(path).is_file() for path in written)
        np.testing.assert_array_equal(cv2.imread(written[1], cv2.IMREAD_UNCHANGED), mask)


# ── 결과를 직접 보고 찾은 문제의 회귀 테스트 ───────────────────
def test_whole_image_patches_avoid_labeled_defects(tmp_path):
    """유사 이미지는 정상만 배운다: 전체 생성 패치에 라벨된 불량이 들어가지 않는다."""
    from gen.diffgen.data import PatchSamples
    ws = _workspace(tmp_path)
    entries = [e for e in ws.images if e["split"] == "train"]
    data = PatchSamples(ws, entries, patch=16, channels=1, samples=300, dilation=1, seed=1, fixed=True)
    labels = {i: ws.read_label(e) for i, e in enumerate(entries)}
    whole = [data[i] for i in range(300)]
    whole = [s for s in whole if s["whole"]]
    assert whole
    for s in whole:                                   # 불량 픽셀(230 밝음, 20 어두움)이 없어야 한다
        pixels = (s["x0"][0] + 1) * 127.5
        assert not ((pixels > 200) | (pixels < 40)).any()


def test_sampler_recomputes_noise_and_is_stochastic_by_default():
    """확률적 샘플링(η=1)이 기본이고, 같은 시드는 같은 결과."""
    import inspect
    from gen.diffgen.diffusion import tiled_sample, shifted_origins
    from gen.diffgen.unet import GenUNet
    assert inspect.signature(tiled_sample).parameters["eta"].default == 1.0
    for shift in range(0, 16, 3):                     # 어떤 밀기에서도 빈틈 없이 덮는다
        origins = shifted_origins(100, 32, 16, shift)
        covered = np.zeros(100, bool)
        for o in origins:
            covered[o:o + 32] = True
        assert covered.all() and origins[0] == 0 and origins[-1] == 68
    model = GenUNet(channels=1, base=8, mults=(1, 2), region_classes=1).eval()
    known, mask = torch.zeros(1, 1, 40, 48), torch.ones(1, 1, 40, 48)
    a = tiled_sample(model, known, mask, region=2, whole=True, window=32, steps=4, generator=torch.Generator().manual_seed(1))
    b = tiled_sample(model, known, mask, region=2, whole=True, window=32, steps=4, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b) and a.abs().max() <= 1


def test_variation_keeps_labeled_defects_and_carries_the_label(trained):
    from gen.diffgen.generate import run_generation
    from gen.diffgen.publish import load_batch
    ws, best = trained
    entry = next(e for e in ws.images if e.get("mask"))
    out = run_generation(ws, str(best), {"mode": "similar", "count": 1, "references": [entry["path"]],
                                         "strength": 0.5, "steps": 3, "device": "cpu"}, log=lambda _m: None)
    folder = Path(out["batch"])
    item = load_batch(folder)["items"][0]
    label = cv2.imread(str(folder / item["mask"]), cv2.IMREAD_UNCHANGED)
    source = ws.read_label(entry)
    assert np.array_equal(label, source) and item["defects"]          # 참조의 라벨이 그대로
    image = cv2.imread(str(folder / item["image"]), cv2.IMREAD_UNCHANGED)
    original = cv2.imread(entry["path"], cv2.IMREAD_UNCHANGED)
    assert np.array_equal(image[source > 0], original[source > 0])     # 불량 픽셀은 바뀌지 않는다


# ── 검토에서 찾은 버그의 회귀 테스트 ──────────────────────────
def test_defect_generation_keeps_labels_already_on_the_base_image(trained):
    """바탕 이미지에 이미 라벨된 불량은 결과 라벨에 남고, 자동 배치는 그 불량을 피한다."""
    from gen.diffgen.generate import run_generation
    from gen.diffgen.publish import load_batch
    ws, best = trained
    entry = next(e for e in ws.images if e.get("mask"))
    source = ws.read_label(entry)
    out = run_generation(ws, str(best), {"mode": "defect", "count": 1, "bases": [entry["path"]], "per_image": 1,
                                         "steps": 2, "seed": 5, "device": "cpu"}, log=lambda _m: None)
    folder = Path(out["batch"])
    item = load_batch(folder)["items"][0]
    label = cv2.imread(str(folder / item["mask"]), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(label[source > 0], source[source > 0])        # 원래 불량의 라벨이 그대로
    new = (label > 0) & (source == 0)
    assert new.any()                                                    # 새 불량도 라벨됨
    near = cv2.dilate((source > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert not (new & near).any()                                       # 기존 불량과 겹치거나 붙지 않음


def test_drawn_region_overlapping_an_existing_defect_does_not_repaint_it(trained):
    """직접 그린 영역의 넓힌 테두리가 기존 불량에 닿아도 그 픽셀은 그대로 (불량은 지워지고 라벨만 남는 일 없음)."""
    from gen.diffgen.generate import Generator
    ws, best = trained
    gen = Generator.load(best, "cpu")
    entry = next(e for e in ws.images if e.get("mask"))
    image = cv2.imread(entry["path"], cv2.IMREAD_UNCHANGED)
    source = ws.read_label(entry)
    ys, xs = np.nonzero(source == 1)
    request = np.zeros_like(source)
    request[ys.min():ys.max() + 1, xs.max() - 2:xs.max() + 6] = 1       # 기존 불량 영역과 겹치게 그리기
    result, label = gen.defects(image, [(request, "crack")], steps=2, seed=1, label=source)
    keep = source > 0
    assert (keep & (request > 0)).any() and (label == 2).sum() > (source == 2).sum()
    assert np.array_equal(result[keep], image[keep]) and np.array_equal(label[keep], source[keep])


def test_grayscale_generator_preserves_color_and_new_class_labels(trained):
    from gen.diffgen.generate import run_generation
    from gen.diffgen.publish import load_batch
    from gen.diffgen.workspace import Workspace, write_png

    ws, best = trained
    separate = Workspace(ws.root / "mixed")
    separate.set_classes([*ws.classes, "later"])
    existing = np.zeros((48, 72), np.uint8)
    existing[8:20, 8:20] = 3
    base = np.full((48, 72, 3), (0, 127, 255), np.uint8)
    write_png(separate.root / "base.png", base)
    separate.add_images([separate.root / "base.png"])
    entry = separate.images[0]
    separate.save_label(entry["id"], existing)
    drawn = np.zeros((48, 72), np.uint8)
    drawn[31:40, 52:62] = 1
    mask = separate.root / "request.png"
    write_png(mask, drawn)
    out = run_generation(separate, best, {"mode": "defect", "steps": 2, "label_mode": "requested",
        "regions": [{"base": entry["path"], "mask": str(mask), "class": "spot"}]}, log=lambda _: None)
    folder = Path(out["batch"])
    [sample] = load_batch(folder)["items"]
    generated = cv2.imread(str(folder / sample["image"]), cv2.IMREAD_UNCHANGED)
    saved = cv2.imread(str(folder / sample["mask"]), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(generated[:25], base[:25])
    assert np.array_equal(saved[existing == 3], existing[existing == 3])
    assert {item["class_name"] for item in sample["defects"]} == {"spot", "later"}


def test_refine_label_keeps_a_defect_that_fills_most_of_the_region():
    """불량이 생성 영역의 절반을 넘어도 라벨이 줄어들지 않는다 (예전: 영역 중앙값 기준 → 거의 다 빠짐)."""
    from gen.diffgen.generate import refine_label
    before = np.full((60, 60), 50, np.uint8)
    after = before.copy()
    rng = np.random.default_rng(0)
    after[10:50, 10:50] = 50 + rng.integers(-3, 4, (40, 40))                   # 다시 그린 정상 (잡음)
    request = np.zeros_like(before)
    cv2.circle(request, (30, 30), 15, 1, -1)
    after[request > 0] = 90                                                    # 큰 불량의 흐린 가장자리 (+40)
    cv2.circle(after, (30, 30), 7, 230, -1)                                    # 밝은 중심 (+180)
    # 영역 중앙값 = 가장자리 밝기(40) → 예전 기준 100 → 중심만 라벨되고 가장자리가 빠졌다
    region = cv2.dilate(request, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    label = refine_label(before, after, region, request)
    assert (label & request).sum() >= 0.95 * request.sum()
    assert not (label & (region > 0) & (cv2.dilate(request, np.ones((3, 3), np.uint8)) == 0)).any()


def test_publish_writes_nothing_when_any_destination_exists(trained, tmp_path):
    """중간 항목의 대상 파일이 이미 있으면 앞 항목도 쓰지 않는다 (다시 추가할 수 있게)."""
    from core.project import ProjectManager
    from gen.diffgen.generate import run_generation
    from gen.diffgen.publish import load_batch, publish
    ws, best = trained
    bases = [e["path"] for e in ws.images if e["split"] == "val"]
    out = run_generation(ws, str(best), {"mode": "defect", "count": 2, "bases": bases, "per_image": 1,
                                         "steps": 2, "seed": 9, "device": "cpu"}, log=lambda _m: None)
    folder = Path(out["batch"])
    batch = load_batch(folder)
    ids = [item["id"] for item in batch["items"]]
    names = sorted({d["class_name"] for item in batch["items"] for d in item["defects"]})
    det = ProjectManager.create_new("d2", "detect", str(tmp_path / "d2"), names)
    blocker = Path(det.data.root) / "images" / "train" / f"dg_{batch['id']}_{ids[1]}.png"
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_bytes(b"x")
    with pytest.raises(FileExistsError, match="아무것도 추가하지 않음"):
        publish(folder, det, ids)
    assert sorted(p.name for p in (Path(det.data.root) / "images" / "train").iterdir()) == [blocker.name]
    assert not any(item.get("published") for item in load_batch(folder)["items"])
    blocker.unlink()
    assert len(publish(folder, det, ids)) == 4                          # 막던 파일을 치우면 정상 추가


def test_publish_rolls_back_a_write_failure_after_creating_the_first_item(tmp_path, monkeypatch):
    import importlib
    from core.project import ProjectManager
    from gen.diffgen.generate import save_batch

    publishing = importlib.import_module("gen.diffgen.publish")
    label = np.zeros((30, 30), np.uint8)
    label[10:16, 12:18] = 1
    item = {"image": np.ones_like(label), "label": label, "mode": "defect"}
    folder = save_batch(tmp_path, {"classes": ["spot"], "image_classes": []}, [item, item])
    ids = [item["id"] for item in publishing.load_batch(folder)["items"]]
    project = ProjectManager.create_new("rollback", "segment", str(tmp_path / "rollback"), ["background", "spot"])
    dataset = Path(project.data.root)
    real_annotate = publishing._annotation
    attempts = []

    def fail_late(*args):
        attempts.append(True)
        if len(attempts) == 2:
            raise OSError("simulated disk write failure")
        return real_annotate(*args)

    with monkeypatch.context() as patch:
        patch.setattr(publishing, "_annotation", fail_late)
        with pytest.raises(OSError, match="simulated disk write failure"):
            publishing.publish(folder, project, ids)
    assert not list(dataset.glob("*/train/*.png"))
    assert not any("published" in row for row in publishing.load_batch(folder)["items"])
    assert len(publishing.publish(folder, project, ids)) == 4


def test_reimport_keeps_labels_edited_in_data_gen(tmp_path):
    """프로젝트를 다시 가져와도 Data Gen에서 고친 라벨은 덮어쓰지 않고, 깨진 이미지는 건너뛴다."""
    from core.project import ProjectManager
    from gen.diffgen.workspace import Workspace
    project = ProjectManager.create_new("p", "segment", str(tmp_path / "p"), ["background", "spot"])
    root = Path(project.data.root)
    masks = _images(root / "images" / "train", count=2)
    for i, mask in enumerate(masks):
        (root / "masks" / "train").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / "masks" / "train" / f"{i}.png"), (mask == 1).astype(np.uint8))
    (root / "images" / "train" / "broken.png").write_bytes(b"not an image")
    ws = Workspace(tmp_path / "ws")
    assert ws.import_project(project, splits=("train",)) == 2
    assert all(Path(entry["path"]).name != "broken.png" for entry in ws.images)
    first = next(e for e in ws.images if e["path"].endswith("0.png"))
    edited = np.zeros((48, 72), np.uint8)
    edited[5:9, 5:9] = 1
    ws.save_label(first["id"], edited)
    ws.import_project(project, splits=("train",))
    assert np.array_equal(Workspace(ws.root).read_label(ws.find(first["id"])), edited)
