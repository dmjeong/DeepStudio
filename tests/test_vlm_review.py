import json
import os
from pathlib import Path
import sys
import time

import pytest
from PIL import Image

from vlm_review.data import check_split, fingerprints, messages, read_rgb, samples, save_review_sample


def test_reviewed_crops_and_renamed_images_cannot_cross_splits(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (32, 24), (40, 80, 120)).save(source)
    root = tmp_path / "data"
    one = save_review_sample(root, "train", "NG", source, (1, 1, 8, 10))
    assert read_rgb(one).size == (7, 9)
    assert save_review_sample(root, "train", "NG", source, (1, 1, 8, 10)) == one
    with pytest.raises(ValueError, match="같은 원본"):
        save_review_sample(root, "test", "NG", source, (12, 3, 22, 8))
    with pytest.raises(ValueError, match="같은 원본"):
        save_review_sample(root, "train", "OK", source, (1, 1, 8, 10))
    with pytest.raises(ValueError, match="다른 분할"):
        check_split([(source, "NG")], ["NG"], fingerprints(samples(root, "train")))
    with pytest.raises(ValueError, match="범위"):
        read_rgb(source, (0, 0, 33, 12))
    with pytest.raises(ValueError, match="없는 클래스"):
        check_split([(source, "new")], ["OK", "NG"], [])


def test_optional_reference_is_first_and_unlabelled_target_is_last():
    ref, candidate = object(), object()
    prompt = messages(["양품", "파손"], candidate, ref)[0]["content"]
    assert [p["image"] for p in prompt if p["type"] == "image"] == [ref, candidate]
    assert "A = 양품" in prompt[-1]["text"] and "B = 파손" in prompt[-1]["text"]
    with pytest.raises(ValueError):
        messages(["양품", "양품"], candidate)


def test_desktop_launches_worker_and_restores_run_path(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from widgets.vlm_review_widget import VlmReviewWidget
    app = QApplication.instance() or QApplication([])
    page = VlmReviewWidget()
    page.script_dir = tmp_path
    python = getattr(sys, "_base_executable", sys.executable)
    monkeypatch.setenv("DVS_VLM_PYTHON", python)
    (tmp_path / "runner.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "Path(__file__).with_suffix('.json').write_text(json.dumps(sys.argv[1:]))\n"
        "print('RESULT ' + str(Path(__file__).parent / '한글 모델'))\n", encoding="utf-8")
    page.start("train")
    assert page.process is not None
    end = time.monotonic() + 8
    while page.process is not None and time.monotonic() < end:
        app.processEvents()
        time.sleep(.01)
    assert page.process is None and page.adapter.text() == str(tmp_path / "한글 모델")
    assert json.loads((tmp_path/"runner.json").read_text())[0] == "train"
    assert "완료" in page.log.toPlainText()
    page.close()


def test_qwen_lora_round_trip_with_real_processor(tmp_path):
    # Optional, offline integration test. Use the official 9B processor files; no 9B weights needed.
    processor_dir = os.environ.get("DVS_TEST_QWEN_PROCESSOR")
    if not processor_dir:
        pytest.skip("Set DVS_TEST_QWEN_PROCESSOR to a local Qwen3.5-9B processor directory")
    import torch
    from safetensors.torch import load_file
    from types import SimpleNamespace
    from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from vlm_review import runner

    processor = AutoProcessor.from_pretrained(processor_dir, local_files_only=True)
    config = Qwen3_5Config.from_pretrained(processor_dir, local_files_only=True)
    for key, value in dict(num_hidden_layers=2, hidden_size=32, intermediate_size=64,
                           num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                           linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
                           linear_num_value_heads=2, layer_types=["linear_attention", "full_attention"],
                           rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                                            "partial_rotary_factor": 1., "mrope_section": [2,3,3],
                                            "mrope_interleaved": True}).items():
        setattr(config.text_config, key, value)
    for key, value in dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                           out_hidden_size=32, num_position_embeddings=64, deepstack_visual_indexes=[]).items():
        setattr(config.vision_config, key, value)
    base = tmp_path/"base"
    Qwen3_5ForConditionalGeneration(config).save_pretrained(base)
    processor.save_pretrained(base)
    for si, split in enumerate(["train", "val", "test"]):
        for ci, name in enumerate(["정상", "크랙"]):
            folder = tmp_path / split / name
            folder.mkdir(parents=True)
            Image.new("RGB", (64, 64), (si+1, ci+1, 50)).save(folder / "칩.png")

    def load(path, bits):
        return Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.float32), processor

    # On a CUDA integration host exercise the real bitsandbytes path with this tiny base as well.
    loader = runner.cuda_model if torch.cuda.is_available() else load
    args = SimpleNamespace(data=tmp_path, output=tmp_path/"runs", base=str(base), adapter=None,
                           reference=tmp_path/"train/정상/칩.png", edge=256, epochs=2, lr=0.001,
                           accumulate=4, seed=42, bits=8, classes=None)
    saved = runner.train(args, loader)
    weights = load_file(saved/"adapter_model.safetensors")
    assert any(torch.count_nonzero(v) for k,v in weights.items() if "lora_B" in k)
    meta = json.loads((saved/"review.json").read_text(encoding="utf-8"))
    assert meta["best_epoch"] in (1, 2) and len(meta["history"]) == 2
    args.adapter, args.action = str(saved), "test"
    report = runner.test_or_review(args, loader)
    metrics = json.loads((report/"metrics.json").read_text(encoding="utf-8"))
    assert metrics["support"] == {"정상": 1, "크랙": 1}
    assert len((report/"predictions.csv").read_text(encoding="utf-8-sig").splitlines()) == 3
    args.action, args.image, args.roi, args.explain = "review", tmp_path/"test/크랙/칩.png", [1, 2, 48, 60], False
    runner.test_or_review(args, loader)


def test_select_a_region_from_the_original_photo(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from widgets.vlm_region_dialog import VlmRegionDialog
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "chip.png"
    Image.new("RGB", (800, 400)).save(path)
    dialog = VlmRegionDialog(path, None)
    dialog.show()
    app.processEvents()
    view = dialog.view
    start, end = view.mapFromScene(126, 160), view.mapFromScene(22, 40)
    QTest.mousePress(view.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, pos=end)
    assert dialog.box is not None
    assert all(abs(actual-expected) <= 1 for actual, expected in zip(dialog.box, (22, 40, 126, 160)))
    dialog.close()
