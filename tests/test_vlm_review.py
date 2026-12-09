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


@pytest.mark.parametrize("key", ["gemma-4-e4b", "ministral-3-3b"])
def test_desktop_launches_worker_and_restores_run_path(tmp_path, monkeypatch, key):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from widgets.vlm_review_widget import VlmReviewWidget
    app = QApplication.instance() or QApplication([])
    page = VlmReviewWidget()
    page.script_dir = tmp_path
    page.model.setCurrentIndex(page.model.findData(key))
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
    command = json.loads((tmp_path/"runner.json").read_text())
    assert command[0] == "train" and command[command.index("--model") + 1] == key
    assert command[command.index("--bits") + 1] == "4"
    assert int(command[command.index("--image-budget") + 1]) == page.budget.currentData()
    assert "완료" in page.log.toPlainText()
    page.close()


@pytest.mark.parametrize(("key", "fixture_env"), [
    ("gemma-4-e4b", "DVS_TEST_GEMMA_PROCESSOR"),
    ("ministral-3-3b", "DVS_TEST_MINISTRAL_PROCESSOR"),
])
def test_vlm_lora_round_trip_with_real_processor(tmp_path, key, fixture_env, capsys):
    # The pinned tokenizer and image processor are real; the backbone is deliberately tiny.
    processor_dir = os.environ.get(fixture_env)
    if not processor_dir:
        pytest.skip(f"Set {fixture_env} to the local official processor files")
    import torch
    from safetensors.torch import load_file
    from types import SimpleNamespace
    from transformers import (AutoConfig, AutoProcessor, Gemma4ForConditionalGeneration,
                              Mistral3ForConditionalGeneration)
    from vlm_review import runner
    from vlm_review.models import MODELS

    spec = MODELS[key]
    gemma = spec.architecture == "gemma4"
    processor = AutoProcessor.from_pretrained(processor_dir, local_files_only=True,
                                               **({} if gemma else {"fix_mistral_regex": True}))
    cfg = AutoConfig.from_pretrained(processor_dir, local_files_only=True).to_dict()
    cfg["text_config"].update(num_hidden_layers=2, hidden_size=16, intermediate_size=32,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    cfg["vision_config"].update(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                                num_hidden_layers=1, head_dim=8)
    if gemma:
        cfg["vision_config"].update(num_key_value_heads=2, global_head_dim=8)
        cfg["audio_config"] = None
        cfg["text_config"].update(num_hidden_layers=4, layer_types=["sliding_attention", "full_attention"] * 2,
                                  global_head_dim=8, hidden_size_per_layer_input=4, num_kv_shared_layers=2)
        cfg["text_config"].pop("per_layer_config", None)
    model_class = Gemma4ForConditionalGeneration if gemma else Mistral3ForConditionalGeneration
    config = model_class.config_class.from_dict(cfg)
    base = tmp_path / "base"
    torch.manual_seed(42)
    from transformers.quantizers.quantizers_utils import should_convert_module
    fixture_model = model_class(config)
    linear = [name for name, module in fixture_model.named_modules() if isinstance(module, torch.nn.Linear)]
    for name in linear:
        assert should_convert_module(name, runner.FULL_PRECISION_MODULES) == name.startswith("model.language_model.")
    fixture_model.save_pretrained(base)
    del fixture_model
    if torch.cuda.is_available():
        processor.save_pretrained(base)
    for si, split in enumerate(["train", "val", "test"]):
        for ci, name in enumerate(["정상", "크랙"]):
            folder = tmp_path / split / name
            folder.mkdir(parents=True)
            Image.new("RGB", (64, 64), (si+1, ci+1, 50)).save(folder / "칩.png")

    def load(selected, path, bits):
        assert selected == spec and path == str(base)
        if torch.cuda.is_available():
            from dataclasses import replace
            tiny = replace(spec, text_width=config.text_config.hidden_size, text_layers=config.text_config.num_hidden_layers)
            return runner.cuda_model(tiny, path, bits)
        return model_class.from_pretrained(path, dtype=torch.float32), processor

    loader = load
    label_names = [chr(65+i) for i in range(26)]
    net, _ = loader(spec, str(base), 4)
    lengths = []
    for budget in (spec.budgets[0], spec.default_budget):
        review = runner.Reviewer(net, processor, label_names, None, budget, spec)
        lengths.append(review.inputs(Image.new("RGB", (800, 600)))["input_ids"].shape[1])
    assert lengths[0] < lengths[1]
    del net, review
    args = SimpleNamespace(data=tmp_path, output=tmp_path/"runs", base=str(base), adapter=None,
                           model=key, reference=tmp_path/"train/정상/칩.png", image_budget=spec.budgets[0],
                           epochs=2, lr=0.001, accumulate=4, seed=42, bits=4, classes=None)
    args.action = "test"
    original = runner.test_or_review(args, loader)
    assert json.loads((original / "metrics.json").read_text())["adapter"] is None
    saved = runner.train(args, loader)
    weights = load_file(saved/"adapter_model.safetensors")
    assert any(torch.count_nonzero(v) for k,v in weights.items() if "lora_B" in k)
    meta = json.loads((saved/"review.json").read_text(encoding="utf-8"))
    assert meta["best_epoch"] in (1, 2) and len(meta["history"]) == 2
    assert meta["model_key"] == key and meta["revision"] == spec.revision
    # A different PC may store the same base at a different path.
    base = base.rename(tmp_path / "복사한 원본")
    args.base = str(base)
    args.adapter, args.action = str(saved), "test"
    args.bits = 8
    report = runner.test_or_review(args, loader)
    metrics = json.loads((report/"metrics.json").read_text(encoding="utf-8"))
    assert metrics["support"] == {"정상": 1, "크랙": 1}
    assert len((report/"predictions.csv").read_text(encoding="utf-8-sig").splitlines()) == 3
    args.bits = 4
    args.action, args.image, args.roi, args.explain = "review", tmp_path/"test/크랙/칩.png", [1, 2, 48, 60], True
    runner.test_or_review(args, loader)
    stdout = capsys.readouterr().out
    assert "예측 클래스:" in stdout and "관찰 설명:" in stdout


def test_old_and_mismatched_adapters_rejected_before_opening_weights(tmp_path):
    from vlm_review.models import MODELS, read_adapter
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"schema": 1, "model": "Qwen/Qwen3.5-9B"}))
    with pytest.raises(ValueError, match="새로 학습"):
        read_adapter(tmp_path, "gemma-4-e4b")
    path.write_text(json.dumps({"schema": 2, "model_key": "ministral-3-3b",
                                "revision": MODELS["ministral-3-3b"].revision}))
    with pytest.raises(ValueError, match="Ministral 3 3B"):
        read_adapter(tmp_path, "gemma-4-e4b")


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
        f"else: print('VLM_SETUP_STARTED'); sys.exit({install_exit})\n", encoding="utf-8")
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
    assert "No suitable Python runtime found" in log and log.count("VLM_SETUP_STARTED") == 1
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
