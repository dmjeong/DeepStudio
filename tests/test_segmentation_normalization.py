"""Train-only statistics through the real segmentation trainer, checkpoints and CPU deployers."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from dataset.segmentation_normalization import checkpoint_normalization, train_image_statistics


def _images(root, channels):
    originals = []
    for split in ("train", "val"):
        for kind in ("images", "masks"):
            (root / kind / split).mkdir(parents=True)
        for i in range(2):
            y, x = np.indices((48, 64))
            a = (78 + 3 * i + x % 18 + y % 17 + (12 if split == "val" else 0)).astype(np.uint8)
            pixels = a if channels == 1 else np.stack((a, 2 * a, 230 - a), axis=-1)
            if split == "train":
                originals.append(pixels.reshape(-1, channels))
            Image.fromarray(pixels).save(root / "images" / split / f"{i}.png")
            Image.fromarray((x > 35).astype(np.uint8)).save(root / "masks" / split / f"{i}.png")
    return np.concatenate(originals).astype(np.float64) / 255


def test_pixel_weighted_stats_constant_channel_and_holdout_guard(tmp_path):
    pairs = []
    for value, shape in [(10, (1, 1)), (240, (2, 4))]:
        path = tmp_path / f"{value}.png"
        Image.new("RGB", shape, (value, 0, 128)).save(path)
        pairs.append((path, None))
    data = SimpleNamespace(pairs=pairs, in_channels=3, is_train=True)
    mean, std = train_image_statistics(data)
    expected = np.array([10] + [240] * 8) / 255
    assert mean == pytest.approx([expected.mean(), 0, 128 / 255])
    assert std == pytest.approx([expected.std(), 1, 1])
    with pytest.raises(InterruptedError):
        train_image_statistics(data, should_stop=lambda: True)
    data.is_train = False
    with pytest.raises(ValueError):
        train_image_statistics(data)
    with pytest.raises(ValueError):
        checkpoint_normalization({"preprocessing": {"normalization_mode": "train"}}, 1)
    with pytest.raises(ValueError):
        checkpoint_normalization({"preprocessing": {"normalization_mode": "train", "mean": [.5], "std": [.2]},
                                  "training_config": {"normalization_mean": [.7]}}, 1)


@pytest.mark.parametrize("channels", [1, 3])
def test_train_restore_export_and_cpu_inference(tmp_path, channels):
    ort = pytest.importorskip("onnxruntime")
    from core.deployed_inference import DeployedInference
    from core.inference_loading import load_inference_engine
    from export.export_onnx import export_checkpoint
    from models.builtin_models import load_builtin_checkpoint
    from train.train_builtin import train_builtin

    torch.manual_seed(31)
    data = tmp_path / "data"
    pixels = _images(data, channels)
    args = dict(input_size=(48, 64), num_classes=2, in_channels=channels, batch_size=2,
                horizontal_flip=0, rotation=0, color_jitter=0, num_workers=0,
                class_names=["background", "scratch"], scheduler_name="none", log=lambda _: None)
    best = train_builtin("unet_lite", data, output_dir=tmp_path / "first", normalization_mode="train", **args)
    ckpt = torch.load(best, map_location="cpu", weights_only=True)
    assert ckpt["training_config"]["normalization_mode"] == ckpt["preprocessing"]["normalization_mode"] == "train"
    for field in ("mean", "std"):
        assert ckpt["training_config"]["normalization_" + field] == ckpt["preprocessing"][field]
    np.testing.assert_allclose(ckpt["preprocessing"]["mean"], pixels.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(ckpt["preprocessing"]["std"], pixels.std(axis=0), atol=1e-12)
    model = load_builtin_checkpoint(ckpt)

    image = data / "images/val/0.png"
    with Image.open(image) as handle:
        raw = np.array(handle).reshape(48, 64, channels)
    x = ((raw / 255 - pixels.mean(axis=0)) / pixels.std(axis=0)).transpose(2, 0, 1)[None].astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    onnx = tmp_path / "model.onnx"
    export_checkpoint(best, onnx, log=lambda _: None)
    config = json.loads(onnx.with_suffix(".json").read_text(encoding="utf-8"))
    assert config["normalize_mean"] == ckpt["preprocessing"]["mean"]
    assert config["normalize_std"] == ckpt["preprocessing"]["std"]
    session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    actual = session.run(None, {session.get_inputs()[0].name: x})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    review = {"min_area": 1, "min_score": 0, "split_dirs": [], "capture_masks": True}
    for engine in (load_inference_engine(best, segment_review=review),
                   DeployedInference(onnx, runtime="onnxruntime", threads=1, segment_review=review)):
        result = engine.infer(str(image))
        assert result.status == "ok", result.error
        np.testing.assert_array_equal(engine._current_label_map, expected[0].argmax(axis=0))

    # Resume must not recalculate moments, even if a training image changed.
    Image.new("L" if channels == 1 else "RGB", (64, 48), 0).save(data / "images/train/0.png")
    train_builtin("unet_lite", data, output_dir=tmp_path / "next", epochs=2,
                  resume=best.parent / "last.pt", **args)
    last = torch.load(tmp_path / "next/last.pt", map_location="cpu", weights_only=True)
    assert last["preprocessing"] == ckpt["preprocessing"]


@pytest.mark.parametrize("train_teacher", [True, False])
def test_distillation_keeps_teacher_normalization_and_zero_padding(tmp_path, train_teacher):
    from models.builtin_models import build_builtin_model, make_builtin_checkpoint
    from train.segmentation_distillation import SegmentationDistiller

    labels = ["background", "crack"]
    model = build_builtin_model("unet_lite", 2, 1).eval()
    if train_teacher:
        model.normalization_mode, model.input_mean, model.input_std = "train", [.24], [.09]
    checkpoint = make_builtin_checkpoint("unet_lite", model, num_classes=2, in_channels=1, class_names=labels)
    path = tmp_path / "teacher.pt"
    torch.save(checkpoint, path)
    d = SegmentationDistiller(path, labels, 1, "cpu", student_normalization=([.75], [.1]),
                              original_size_region=(30, 31))
    seen = []
    d.teacher.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    image = torch.zeros(1, 1, 32, 32)
    image[..., :31, :30] = -1
    d(image, torch.zeros(1, 2, 32, 32), torch.zeros(1, 32, 32, dtype=torch.long), torch.tensor(0.))
    expected = torch.zeros_like(image)
    expected[..., :31, :30] = (.65 - .24) / .09 if train_teacher else (.65 - .449) / .226
    torch.testing.assert_close(seen[0], expected)


def test_patch_sampling_and_scale_do_not_bias_input_statistics(tmp_path):
    from train.train_builtin import train_builtin

    pixels = _images(tmp_path / "data", 1)
    best = train_builtin("unet_lite", tmp_path / "data", num_classes=2, input_size=32, in_channels=1,
                         output_dir=tmp_path / "run", epochs=1, batch_size=2, num_workers=0,
                         normalization_mode="train", patch_training=True, patch_scale=.75,
                         patches_per_image=2, rotation=20, horizontal_flip=1, color_jitter=.3, log=lambda _: None)
    prep = torch.load(best, map_location="cpu", weights_only=True)["preprocessing"]
    assert prep["mean"] == pytest.approx([pixels.mean()])
    assert prep["std"] == pytest.approx([pixels.std()])


def test_gray_adapters_replicate_train_standardized_pixels():
    from models.builtin_models import build_builtin_model, load_builtin_checkpoint, make_builtin_checkpoint
    from models.transformer_segmenters import TransformerSegmenter

    x = torch.randn(1, 1, 32, 32)
    model = build_builtin_model("dinov2_vits14", 2, 1).eval()
    model.normalization_mode, model.input_mean, model.input_std = "train", [.8], [.05]
    checkpoint = make_builtin_checkpoint("dinov2_vits14", model, num_classes=2, in_channels=1)
    restored = load_builtin_checkpoint(checkpoint)
    torch.testing.assert_close(restored.backbone_input(x), x.repeat(1, 3, 1, 1))
    # Isolate the shared SegFormer/Mask2Former adapter without installing a transformer runtime.
    head = SimpleNamespace(gray=True, normalization_mode="train", model_id="segformer_b2",
                           net=lambda **kw: SimpleNamespace(logits=kw["pixel_values"]))
    logits, _ = TransformerSegmenter._outputs(head, x)
    torch.testing.assert_close(logits, x.repeat(1, 3, 1, 1))
