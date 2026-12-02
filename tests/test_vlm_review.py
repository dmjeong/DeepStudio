import json
import os
import subprocess
import sys
import sysconfig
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


def test_setup_discovery_prefers_app_python_and_skips_frozen_exe(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from widgets import vlm_review_widget as widget
    managed = tmp_path / "not installed" / "python.exe"
    app_python = tmp_path / "PyCharm 환경" / "python.exe"
    app_python.parent.mkdir()
    app_python.touch()
    monkeypatch.setattr(sys, "executable", str(app_python))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setattr(widget.shutil, "which", lambda name: {"py": "launcher.exe", "python": str(app_python)}.get(name))
    assert widget.setup_python_candidates(managed) == [(str(app_python),), ("launcher.exe", "-3.11")]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(widget.shutil, "which", lambda name: "launcher.exe" if name == "py" else None)
    assert widget.setup_python_candidates(managed) == [("launcher.exe", "-3.11")]


@pytest.mark.parametrize("install_exit", [0, 1])
def test_vlm_setup_recovers_from_missing_launcher_but_preserves_install_errors(tmp_path, install_exit):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from widgets.vlm_review_widget import VlmReviewWidget
    app = QApplication.instance() or QApplication([])
    page = VlmReviewWidget()
    page.script_dir = tmp_path / "설치 폴더"
    page.script_dir.mkdir()
    (page.script_dir / "setup_runtime.py").write_text(
        "import sys\n"
        "if '--check-python' in sys.argv: print('DVS_VLM_PYTHON_OK')\n"
        f"else: print('QWEN_SETUP_STARTED'); sys.exit({install_exit})\n", encoding="utf-8")
    python = sys.executable
    candidates = iter([(str(tmp_path / "missing.exe"),),
                       (python, "-c", "import sys; print('No suitable Python runtime found'); sys.exit(103)"),
                       (python, "-c", "pass"), (python,), ("must-not-retry-after-setup",)])
    page.probe_next(candidates)
    end = time.monotonic() + 10
    while page.process is not None and time.monotonic() < end:
        app.processEvents()
        time.sleep(.01)
    assert page.process is None and all(btn.isEnabled() for btn in page.actions)
    log = page.log.toPlainText()
    assert "No suitable Python runtime found" in log and log.count("QWEN_SETUP_STARTED") == 1
    assert "must-not-retry" not in log
    assert ("종료 코드 1" if install_exit else "완료") in log
    page.close()


@pytest.mark.parametrize(("version", "platform", "accepted"),
                         [((3, 11), "win-amd64", True), ((3, 12), "win-amd64", False),
                          ((3, 11), "win32", False), ((3, 11), "win-arm64", False)])
def test_setup_checks_actual_python_before_install(monkeypatch, version, platform, accepted):
    from vlm_review import setup_runtime
    monkeypatch.setattr(setup_runtime.sysconfig, "get_platform", lambda: platform)
    monkeypatch.setattr(sys, "version_info", version)
    if accepted:
        setup_runtime.check_python()
    else:
        with pytest.raises(SystemExit, match="Python 3.11 필요"):
            setup_runtime.check_python()


def test_actual_setup_script_probe_leaves_environment_untouched(tmp_path):
    from vlm_review import setup_runtime
    check = subprocess.run([sys.executable, "-I", "-X", "utf8", setup_runtime.__file__, "--check-python"],
                           env={**os.environ, "LOCALAPPDATA": str(tmp_path)}, capture_output=True,
                           encoding="utf-8", timeout=10)
    supported = sys.version_info[:2] == (3, 11) and sysconfig.get_platform() == "win-amd64"
    assert (check.returncode == 0) == supported
    assert ("DVS_VLM_PYTHON_OK" in check.stdout) == supported
    assert not list(tmp_path.iterdir())


def test_setup_manual_python_choice(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    from widgets.vlm_review_widget import VlmReviewWidget
    app = QApplication.instance() or QApplication([])
    page = VlmReviewWidget()
    page.script_dir = tmp_path
    (tmp_path / "setup_runtime.py").write_text(
        "import sys\nprint('DVS_VLM_PYTHON_OK' if '--check-python' in sys.argv else 'MANUAL_SETUP')\n")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (sys.executable, ""))
    def pick_python():
        box = app.activeModalWidget()
        assert isinstance(box, QMessageBox)
        next(btn for btn in box.buttons() if btn.text() == "python.exe 선택").click()
    QTimer.singleShot(0, pick_python)
    page.probe_next(iter([]))
    end = time.monotonic() + 10
    while page.process is not None and time.monotonic() < end:
        app.processEvents()
        time.sleep(.01)
    assert page.process is None and "MANUAL_SETUP" in page.log.toPlainText()
    page.close()
