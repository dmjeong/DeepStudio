import base64
import csv
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest
from PIL import Image

from vlm_review import comparison as cmp


@pytest.fixture
def data(tmp_path):
    for idx, name in enumerate(["정상", "크랙"]):
        folder = tmp_path / "test" / name
        folder.mkdir(parents=True)
        Image.new("RGB", (73, 51), (12, idx * 115, 219)).save(folder / "sample.png")
    return tmp_path


def reply(content, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"role": "assistant", "content": content,
                                                               "reasoning_content": "Maybe the answer is A."}}]}


def test_comparison_uses_identical_inputs_and_counts_all_outcomes(data, tmp_path, monkeypatch):
    current = []
    all_calls = {}
    answers = (["B", "?"], ["A", "A"], ["A", "B"])
    job = cmp.Comparison()
    monkeypatch.setattr(cmp.shutil, "which", lambda _: None)

    @contextmanager
    def serve(_, model, files, folder, log):
        assert not current
        assert all(model.revision in files[i] for i in [1, 3])
        current.append(model.key)
        all_calls[model.key] = []
        yield 4141, model.key
        current.pop()

    def request(port, route, payload):
        assert port == 4141 and route == "/v1/chat/completions" and payload["model"] == current[0]
        content = payload["messages"][0]["content"]
        assert [p["type"] for p in content] == ["text", "image_url", "text", "image_url", "text"]
        assert "sample.png" not in str(content)
        assert not payload["cache_prompt"] and payload["temperature"] == 0
        encoded = content[-2]["image_url"]["url"].split(",")[1]
        assert Image.open(io.BytesIO(base64.b64decode(encoded))).size == (30, 25)
        calls = all_calls[current[0]]
        calls.append(content)
        pos = len(calls) - 2
        if pos < 0:
            return reply("A")
        k = list(all_calls).index(current[0])
        return reply(answers[k][pos], "length" if k == 2 and pos == 1 else "stop")

    ref = tmp_path / "ref.png"
    Image.new("RGB", (30, 25), (123, 99, 15)).save(ref)
    monkeypatch.setattr(job, "serve", serve)
    monkeypatch.setattr(cmp, "request", request)
    folder = job.run("llama-server", data, tmp_path / "output", normal="정상", reference=ref, roi=(1, 2, 31, 27))
    report = json.loads((folder / "metrics.json").read_text("utf-8"))
    assert list(all_calls.values())[0] == list(all_calls.values())[1] == list(all_calls.values())[2]
    assert report["complete"] and len(report["image_sha256"]) == 2
    assert report["models"]["instruct"]["false_reject"] == 1
    assert report["models"]["instruct"]["abstain"] == 1
    assert report["models"]["reasoning"]["false_accept"] == 1
    assert report["models"]["inkling"]["invalid"] == 1
    assert report["models"]["inkling"]["correct"] == 1
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as s:
        rows = list(csv.DictReader(s))
    assert rows[1]["inkling_predicted"] == "" and rows[1]["inkling_status"] == "incomplete"


def test_partial_model_failure_preserves_next_candidates(data, tmp_path, monkeypatch):
    job = cmp.Comparison()
    monkeypatch.setattr(cmp.shutil, "which", lambda _: None)

    @contextmanager
    def serve(_, model, *args):
        if model.key == "reasoning":
            raise RuntimeError("모델 로드 실패")
        yield 4141, model.key

    monkeypatch.setattr(job, "serve", serve)
    monkeypatch.setattr(cmp, "request", lambda *args: reply("A"))
    folder = job.run("test", data, tmp_path / "out")
    rows = json.loads((folder / "metrics.json").read_text("utf-8"))
    assert not rows["complete"] and rows["models"]["reasoning"]["evaluated"] == 0
    assert rows["models"]["inkling"]["complete"] and rows["models"]["reasoning"]["error"]
    with pytest.raises(ValueError, match="GGUF 파일"):
        job.run("test", data, tmp_path / "new", weights=tmp_path)
    assert not (tmp_path / "new").exists()


def test_cancel_stops_rotation(data, tmp_path, monkeypatch):
    job = cmp.Comparison()
    monkeypatch.setattr(cmp.shutil, "which", lambda _: None)

    @contextmanager
    def serve(*args):
        job.cancel()
        yield 999, "instruct"

    monkeypatch.setattr(job, "serve", serve)
    folder = job.run("test", data, tmp_path / "out")
    result = json.loads((folder / "metrics.json").read_text("utf-8"))
    assert not result["complete"] and list(result["models"]) == ["instruct"]
    assert result["models"]["instruct"]["error"] == "중단됨"


def test_desktop_comparison_displays_saved_results(data, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from widgets.vlm_comparison_dialog import VlmComparisonDialog
    import sys
    import time
    app = QApplication.instance() or QApplication([])
    page = VlmComparisonDialog(data, data / "results", ["정상", "크랙"], "", None)
    page.binary.setText(sys.executable)
    page.weights.clear()
    monkeypatch.setattr(page.settings, "setValue", lambda *args: None)
    monkeypatch.setattr(cmp.shutil, "which", lambda _: None)

    @contextmanager
    def serve(*args):
        yield 4200, "key"

    monkeypatch.setattr(cmp.Comparison, "serve", serve)
    monkeypatch.setattr(cmp, "request", lambda *args: reply("B"))
    page.launch()
    until = time.monotonic() + 8
    while page.worker is not None and time.monotonic() < until:
        app.processEvents()
        time.sleep(.01)
    assert page.worker is None and page.summary.rowCount() == 3 and page.images.rowCount() == 2
    assert page.images.item(0, 2).text() == "크랙"
    assert page.open_folder.isEnabled()
    page.close()


def test_real_llama_multimodal_transport_with_fixture(data, tmp_path, monkeypatch):
    params = [os.environ.get(x) for x in ("DVS_TEST_LLAMA_SERVER", "DVS_TEST_GGUF", "DVS_TEST_MMPROJ")]
    if not all(params):
        pytest.skip("Set DVS_TEST_LLAMA_SERVER, DVS_TEST_GGUF and DVS_TEST_MMPROJ to exercise a real vision server.")
    server, weights, projector = map(Path, params)
    model = cmp.Candidate("smoke", "Transport fixture", "", "", weights.name, projector.name)
    assert weights.parent == projector.parent
    monkeypatch.setattr(cmp, "CANDIDATES", [model])
    folder = cmp.Comparison().run(server, data, tmp_path / "out", weights=weights.parent)
    report = json.loads((folder / "metrics.json").read_text("utf-8"))
    assert report["complete"], report["models"]["smoke"]["error"]
    assert report["models"]["smoke"]["evaluated"] == 2


def test_gpu_samples_do_not_combine_cards(monkeypatch):
    import subprocess
    import threading
    observed = threading.Event()

    def query(*args, **kwargs):
        observed.set()
        return subprocess.CompletedProcess(args, 0, b"0, 6543\n1, 400\n2, [N/A]\n")

    peaks = {}
    monkeypatch.setattr(cmp.shutil, "which", lambda _: "fake-smi")
    monkeypatch.setattr(cmp.subprocess, "run", query)
    with cmp.gpu_samples(peaks):
        assert observed.wait(2)
    assert peaks == {"0": 6543, "1": 400}
