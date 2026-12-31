"""A tile edge can reverse the Best ranking even on the *same* labeled image."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "gui")]
torch = pytest.importorskip("torch")
from core.inference_engine import InferenceOperations
from dataset.loaders import create_segmentation_loaders, get_normalize_params
from train import train_builtin as trainer
from train.checkpoint import tiling_contract
from train.patch_validation import batch_count
from train.segmentation_loss import SegmentationLoss


def _save(root, image, mask, name="0"):
    for split in ("train", "val"):
        for folder, data in (("images", image), ("masks", mask)):
            path = root / folder / split / f"{name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if data is not None:
                Image.fromarray(data if split == "val" else np.flipud(data)).save(path)


class _Probe(torch.nn.Module):
    """One train step per epoch. A misses tile edges, B misses the faint area."""
    global_attention = True

    def __init__(self):
        super().__init__()
        self.weight_provenance = {"source": "test"}
        self.head = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("epoch", torch.zeros((), dtype=torch.long))
        interior = torch.zeros(448, 448, dtype=torch.bool)
        interior[16:-16, 16:-16] = True
        self.register_buffer("interior", interior)

    def forward(self, inputs):
        if self.training:
            self.epoch.add_(1)
        mean, std = get_normalize_params(1)
        pixels = (inputs[:, 0] * std[0] + mean[0]) * 255
        positive = (pixels > 100) & self.interior if self.epoch == 1 else pixels > 160
        score = positive.float() * 8 - 4 + self.head * 0
        return torch.stack([-score, score], dim=1)


def test_best_follows_stitched_prediction_despite_reversed_tile_ranking(tmp_path, monkeypatch):
    image = np.full((2048, 2048), 40, np.uint8)
    image[1032:1036, 64:1984] = 200
    image[1032:1036, 560:608] = 120
    mask = (image != 40).astype(np.uint8)
    data = tmp_path / "data"
    _save(data, image, mask)
    _, loader = create_segmentation_loaders(str(data), batch_size=2, in_channels=1,
                                            num_classes=2, num_workers=0, patch_size=448)
    probe = _Probe()
    old, inference = [], []
    engine = InferenceOperations()
    engine.model = probe
    for epoch in [1, 2]:
        probe.epoch.fill_(epoch)
        # A bare iterator exercises the previous independent-tile metric.
        _, score = trainer._segmentation_epoch(probe, iter(loader), SegmentationLoss(2))
        old.append(score)
        probs = engine._patch_probabilities(image, tiling_contract(448), *get_normalize_params(1), "cpu")
        assert engine._tile_count == 36
        labels = probs.argmax(0).numpy()
        inference.append(float(np.mean([((mask == c) & (labels == c)).sum() /
                                        ((mask == c) | (labels == c)).sum() for c in [0, 1]])))
    assert old[0] < old[1] and inference[0] > inference[1]

    monkeypatch.setattr(trainer, "build_builtin_model", lambda *a, **k: _Probe())
    path = trainer.train_builtin("unet_lite", data, num_classes=2, input_size=448, in_channels=1,
                                 num_workers=0, epochs=2, patches_per_image=1, batch_size=2,
                                 scheduler_name="none", patch_training=True, class_report=True,
                                 output_dir=tmp_path / "run", log=lambda _: None)
    saved = torch.load(path, weights_only=True)
    history = json.loads((path.parent / "training.json").read_text(encoding="utf-8"))
    assert history["best_epoch"] == 1 and saved["epoch"] == 0
    assert saved["metric"] == 1.
    assert saved["training_config"]["validation_inference"] == "tiles"
    assert [r["val_metric"] for r in history["metrics_history"]] == pytest.approx(inference)
    for row in history["metrics_history"]:
        assert row["per_class"][1]["support"] == 7680
        assert sum(c["support"] for c in row["per_class"]) == image.size


@pytest.mark.parametrize("height,width,channels,scale", [(131,189,3,.77), (31,65,1,.45), (65,65,3,1.)])
@pytest.mark.parametrize("attention", [True, False])
def test_restore_to_original_before_scoring_and_weighted_loss(tmp_path, height, width, channels, scale, attention):
    from core.segment_defects import upsample_labels

    rng = np.random.default_rng(904)
    image = rng.integers(0, 256, (height, width, channels), np.uint8).squeeze()
    mask = rng.integers(0, 3, (height, width), np.uint8)
    mask[:4, :] = 255
    _save(tmp_path, image, mask)
    _, loader = create_segmentation_loaders(str(tmp_path), batch_size=2, in_channels=channels,
                                            num_workers=0, num_classes=3, patch_size=32, patch_scale=scale)
    ds = loader.dataset
    ds.mean, ds.std = [.3] * channels, [.2] * channels
    model = torch.nn.Conv2d(channels, 3, kernel_size=3, padding=1)
    model.global_attention = attention
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(rng.normal(0, .12, model.weight.shape)))
        model.bias.zero_()
    engine = InferenceOperations()
    engine.model = model.eval()
    probs = engine._patch_probabilities(image, tiling_contract(32, scale), ds.mean, ds.std, "cpu")
    restored = torch.from_numpy(np.stack([upsample_labels(p, width, height) for p in probs.numpy()]))
    target = torch.from_numpy(mask).long()
    criterion = SegmentationLoss(3, loss="ce_dice", weights=[.5, 1., 2.], label_smoothing=.1)
    expected = criterion(restored.log()[None], target[None])
    progress, metrics, report = [], {}, {}
    loss, miou = trainer._segmentation_epoch(model, loader, criterion, metrics_out=metrics,
                                             progress=progress.append, class_report_out=report)
    assert progress == list(range(1, (batch_count(loader) if attention else 1) + 1))
    assert loss == metrics["val_loss"] == pytest.approx(float(expected), abs=2e-6)
    keep = target != 255
    truth, pred = target[keep], restored.argmax(0)[keep]
    assert report["truth"] == truth.bincount(minlength=3).tolist()
    assert report["predicted"] == pred.bincount(minlength=3).tolist()
    ious = np.array([float(((truth == i) & (pred == i)).sum() / ((truth == i) | (pred == i)).sum())
                     for i in range(3)])
    assert miou == pytest.approx(ious.mean())
    assert metrics["dice_score"] == pytest.approx(np.mean(2 * ious / (1 + ious)))


def test_stop_all_excluded_and_implicit_background(tmp_path):
    image = np.full((49, 77), 120, dtype=np.uint8)
    _save(tmp_path, image, np.full_like(image, 255))
    model = torch.nn.Conv2d(1, 2, 1)
    def validate(**kwargs):
        _, loader = create_segmentation_loaders(str(tmp_path), batch_size=1, in_channels=1,
                                                num_workers=0, num_classes=2, patch_size=32)
        return trainer._segmentation_epoch(model, loader, SegmentationLoss(2), **kwargs)

    with pytest.raises(ValueError, match="no labeled pixels"):
        validate()
    progress = []
    with pytest.raises(trainer._Stopped):
        validate(should_stop=lambda: bool(progress), progress=progress.append)
    assert progress == [1]
    _save(tmp_path, image[:17], None, "background")
    report = {}
    validate(class_report_out=report)
    assert report["truth"] == [17 * 77, 0]


def test_resume_cannot_mix_old_tile_scores_with_stitched_best(tmp_path):
    image = np.full((45, 60), 80, np.uint8)
    image[20:24, 24:28] = 200
    data = tmp_path / "data"
    _save(data, image, (image > 100).astype(np.uint8))
    def run(name, **extra):
        return trainer.train_builtin("unet_lite", data, input_size=32, in_channels=1, num_classes=2,
                                     batch_size=2, num_workers=0, patch_training=True, patches_per_image=2,
                                     output_dir=tmp_path / name, log=lambda _: None, **extra)
    best = run("first", epochs=1)
    checkpoint = torch.load(best, weights_only=True)
    assert checkpoint["training_config"]["validation_inference"] == "whole_preferred"
    assert run("second", epochs=2, resume=best).is_file()
    checkpoint["training_config"].pop("validation_basis")
    torch.save(checkpoint, best)
    with pytest.raises(ValueError, match="패치 검증 기준"):
        run("mixed", epochs=2, resume=best)
    assert run("transfer", epochs=1, initial_weights=best).is_file()


def test_epoch_layer_debug_observes_first_stitched_forward(tmp_path):
    from types import SimpleNamespace
    from core.layer_debug_session import LayerDebugSession

    image = np.full((53, 75), 90, np.uint8)
    image[20:24, 24:28] = 210
    data = tmp_path / "data"
    _save(data, image, (image > 100).astype(np.uint8))
    calls = []
    options = SimpleNamespace(layer_debug_patterns="auto", layer_debug_batches=1, layer_debug_per_epoch=True)
    record = SimpleNamespace(config_snapshot={}, run_id="test")
    observer = LayerDebugSession(options, tmp_path, record, calls.append)
    trainer.train_builtin("unet_lite", data, input_size=32, in_channels=1, num_classes=2,
                          batch_size=2, num_workers=0, epochs=2, patch_training=True, patches_per_image=2,
                          output_dir=tmp_path / "run", observer=observer, log=lambda _: None)
    assert [(s["epoch"], s["phase"]) for s in calls] == [
        (1, "train"), (1, "validation"), (2, "train"), (2, "validation")]
    assert not observer.active
    for sample in calls[1::2]:
        assert sample["batch"] == 1 and sample["layers"]
        assert all("eval_output" in layer and "gradient" not in layer for layer in sample["layers"].values())


def test_cnn_oom_restarts_all_originals_and_resumes_same_basis(tmp_path, monkeypatch):
    from train import patch_validation
    shape = (49, 77)
    for i in (1, 2):
        image = np.full(shape, 80 + i, np.uint8)
        image[23:25, :] = 200
        _save(tmp_path, image, (image > 100).astype(np.uint8), str(i))
    whole, calls = patch_validation._whole, []
    def exhaust(*args):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("out of memory")
        return whole(*args)
    monkeypatch.setattr(patch_validation, "_whole", exhaust)
    args = dict(input_size=32, in_channels=1, num_classes=2, batch_size=2,
                num_workers=0, patch_training=True, patches_per_image=2, class_report=True,
                class_names=["background", "crack"], log=lambda _: None)
    first = tmp_path / "initial"
    trainer.train_builtin("unet_lite", tmp_path, epochs=2, output_dir=first, **args)
    trainer.train_builtin("unet_lite", tmp_path, epochs=3, resume=first / "last.pt",
                          output_dir=tmp_path / "resumed", **args)
    assert len(calls) == 2
    ckpt = torch.load(tmp_path / "resumed/last.pt", weights_only=True, map_location="cpu")
    assert ckpt["training_config"]["validation_tiles_after_oom"]
    assert ckpt["training_config"]["validation_basis"] == "stitched_original_v1"
    for row in ckpt["metrics_history"]:
        assert sum(c["support"] for c in row["per_class"]) == np.prod(shape) * 2
