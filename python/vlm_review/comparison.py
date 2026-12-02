"""Compare three untuned vision models sequentially through local llama.cpp servers."""
import base64
import csv
import hashlib
import http.client
import io
import json
import math
from pathlib import Path
import secrets
import shutil
import socket
import statistics
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass

from vlm_review.data import check_split, fingerprints, messages, read_rgb, samples


@dataclass(frozen=True)
class Candidate:
    key: str
    title: str
    repo: str
    revision: str
    weights: str
    projector: str

    def files(self, folder):
        if folder is None:
            prefix = f"https://huggingface.co/{self.repo}/resolve/{self.revision}/"
            return ["--model-url", prefix + self.weights, "--mmproj-url", prefix + self.projector]
        paths = [Path(folder) / filename for filename in (self.weights, self.projector)]
        for path in paths:
            if not path.is_file():
                raise ValueError(f"GGUF 파일을 찾을 수 없습니다: {path}")
        return ["-m", str(paths[0].resolve()), "--mmproj", str(paths[1].resolve())]


def ministral(variant, revision):
    name = f"Ministral-3-3B-{variant}-2512"
    return Candidate(variant.lower(), f"Ministral {variant} Q8", f"lmstudio-community/{name}-GGUF",
                     revision, f"{name}-Q8_0.gguf", f"mmproj-{name}-F16.gguf")


CANDIDATES = (
    ministral("Instruct", "94b49547f1931930f002226bc0a68b5f10a4ee25"),
    ministral("Reasoning", "1085e1f5fa56a37c1617bb55fc0d89cd1f5f94b5"),
    Candidate("inkling", "Inkling 2 Mini Q2_K", "bartowski/Inkling-2-Mini-GGUF",
              "ad66863fd3b7f3236c0b7a0862412c9e00f78a6e", "Inkling-2-Mini-Q2_K.gguf", "mmproj-Inkling-2-Mini-f16.gguf"),
)
CONTEXT = 8192
MAX_TOKENS = 2048
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def image_bytes(path, box=None):
    image = read_rgb(path, box)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def data_url(png):
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def prompt(classes, image, reference):
    chat = messages(classes, image, reference)
    content = chat[0]["content"]
    content[-1]["text"] += "\nUse ? if the image is insufficient. In the final answer return only the letter or ?."
    for i, part in enumerate(content):
        if part["type"] == "image":
            content[i] = {"type": "image_url", "image_url": {"url": part["image"]}}
    return chat


def request(port, route, payload=None, timeout=300):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        connection.request("POST" if body is not None else "GET", route, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} · {raw.decode(errors='replace')[:500]}")
        return json.loads(raw)
    finally:
        connection.close()


def verdict(response, classes):
    choice = response["choices"][0]
    answer = (choice["message"].get("content") or "").strip()
    if choice.get("finish_reason") != "stop":
        return "", "incomplete", answer
    if answer == "?":
        return "", "abstain", answer
    if len(answer) == 1 and "A" <= answer < chr(65 + len(classes)):
        return classes[ord(answer) - 65], "ok", answer
    return "", "invalid", answer


def stop_process(process):
    if process is not None and process.poll() is None:
        with suppress(OSError):
            process.terminate()


@contextmanager
def gpu_samples(peaks):
    """Sample whole-device usage, including other processes; leave unavailable values missing."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        yield
        return
    done = threading.Event()

    def sample():
        while not done.is_set():
            try:
                result = subprocess.run([smi, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                        capture_output=True, timeout=3, creationflags=NO_WINDOW)
            except (OSError, subprocess.TimeoutExpired):
                return
            if result.returncode:
                return
            for row in csv.reader(result.stdout.decode("ascii", errors="replace").splitlines()):
                if len(row) == 2 and row[1].strip().isdigit():
                    gpu = row[0].strip()
                    peaks[gpu] = max(peaks.get(gpu, 0), int(row[1].strip()))
            done.wait(.5)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def summarize(rows, classes, normal):
    total = len(rows)
    correct = sum(row["predicted"] == row["expected"] for row in rows)
    durations = sorted(row["ms"] for row in rows)
    by_class = {}
    for name in classes:
        group = [row for row in rows if row["expected"] == name]
        by_class[name] = {"correct": sum(row["predicted"] == name for row in group), "total": len(group)}
    return {"evaluated": total, "correct": correct, "by_class": by_class,
            "false_accept": sum(r["expected"] != normal and r["predicted"] == normal for r in rows) if normal else None,
            "false_reject": sum(r["expected"] == normal and r["status"] == "ok" and r["predicted"] != normal for r in rows) if normal else None,
            "abstain": sum(r["status"] == "abstain" for r in rows),
            "invalid": sum(r["status"] in {"invalid", "incomplete"} for r in rows),
            "p50_ms": statistics.median(durations) if total else None,
            "p95_ms": durations[math.ceil(total * .95) - 1] if total else None}


class Comparison:
    def __init__(self):
        self.stopped = threading.Event()
        self.server = None

    def cancel(self):
        self.stopped.set()
        stop_process(self.server)

    def check(self):
        if self.stopped.is_set():
            raise InterruptedError("비교를 중단했습니다.")

    @contextmanager
    def serve(self, binary, candidate, files, folder, log):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        alias = f"dvs-{candidate.key}-{secrets.token_hex(6)}"
        args = [str(binary), *files, "--host", "127.0.0.1", "--port", str(port), "--alias", alias,
                "--parallel", "1", "-c", str(CONTEXT), "--jinja", "--reasoning-format", "auto"]
        logfile = folder / f"{candidate.key}-server.log"
        with logfile.open("wb") as output:
            self.check()
            self.server = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                          creationflags=NO_WINDOW)
            try:
                start = time.monotonic()
                next_log = start + 20
                while True:
                    self.check()
                    if self.server.poll() is not None:
                        with logfile.open("rb") as reader:
                            reader.seek(max(0, logfile.stat().st_size - 1500))
                            tail = reader.read().decode("utf-8", errors="replace").strip()
                        raise RuntimeError(f"실행기 종료 · {logfile.name}\n{tail}")
                    try:
                        listing = request(port, "/v1/models", timeout=1)
                        if any(alias == item.get("id") or alias in (item.get("aliases") or [])
                               for item in listing.get("data", [])):
                            break
                    except (OSError, http.client.HTTPException, RuntimeError, ValueError):
                        pass
                    now = time.monotonic()
                    if now - start > 3600:
                        raise RuntimeError(f"60분 안에 모델이 준비되지 않았습니다. {logfile.name}을 확인하세요.")
                    if now >= next_log:
                        log(f"{candidate.title} 파일 준비·로드 중 ({int(now - start)}초) · {logfile.name}")
                        next_log = now + 30
                    self.stopped.wait(.25)
                yield port, alias
            finally:
                stop_process(self.server)
                try:
                    self.server.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.server.kill()
                    self.server.wait()
                self.server = None

    def run(self, binary, data, output, *, classes=None, normal=None, weights=None, reference=None, roi=None, log=print):
        rows = samples(data, "test")
        if classes is None:
            classes = sorted({name for _, name in rows})
        messages(classes, None)
        unknown = {name for _, name in rows} - set(classes)
        if unknown or (normal and normal not in classes):
            raise ValueError("시험 폴더의 클래스와 정상 클래스 설정을 확인하세요.")
        assets = [candidate.files(weights) for candidate in CANDIDATES]
        ref_image, ref_digest = None, None
        if reference:
            ref = image_bytes(reference)
            ref_image, ref_digest = data_url(ref), hashlib.sha256(ref).hexdigest()
            check_split(rows, classes, fingerprints([(reference, "")]))
        # Hash the common inputs up front, without keeping a second copy of the dataset.
        paths = [str(path.relative_to(Path(data) / "test")) for path, _ in rows]
        digests = []
        for path, _ in rows:
            self.check()
            digests.append(hashlib.sha256(image_bytes(path, roi)).hexdigest())
        Path(output).mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="comparison-", dir=output))
        log(f"결과 폴더 · {folder}")
        report = {"classes": classes, "normal": normal, "reference_sha256": ref_digest, "roi": roi,
                  "context": CONTEXT, "max_tokens": MAX_TOKENS, "temperature": 0, "seed": 42,
                  "images": paths, "weights_source": str(weights) if weights else "pinned_download",
                  "models": {}, "complete": False}
        runs = {}
        report["image_sha256"] = digests
        for candidate, files in zip(CANDIDATES, assets):
            results = runs[candidate.key] = []
            error = None
            peaks = {}
            log(f"{candidate.title} 준비 중")
            try:
                self.check()
                with gpu_samples(peaks), self.serve(binary, candidate, files, folder, log) as (port, alias):
                    for i in range(-1, len(rows)):
                        self.check()
                        index = max(i, 0)
                        png = image_bytes(rows[index][0], roi)
                        if hashlib.sha256(png).hexdigest() != digests[index]:
                            raise ValueError(f"비교 중 검사 이미지가 변경되었습니다: {paths[index]}")
                        image = data_url(png)
                        payload = {"model": alias, "messages": prompt(classes, image, ref_image), "seed": 42,
                                   "temperature": 0, "max_tokens": MAX_TOKENS, "cache_prompt": False}
                        start = time.perf_counter()
                        response = request(port, "/v1/chat/completions", payload)
                        ms = round((time.perf_counter() - start) * 1000, 2)
                        predicted, status, raw = verdict(response, classes)
                        if i >= 0:
                            results.append({"expected": rows[i][1], "predicted": predicted, "status": status,
                                            "ms": ms, "answer": raw})
                            log(f"{candidate.title} · {i+1}/{len(rows)} · {paths[i]} · {predicted or status} · {ms:.0f} ms")
            except (OSError, RuntimeError, ValueError, KeyError, IndexError, http.client.HTTPException) as exc:
                error = "중단됨" if self.stopped.is_set() else str(exc)
                log(f"{candidate.title} · {error}")
            info = summarize(results, classes, normal)
            info.update(candidate=asdict(candidate), error=error, complete=not error and len(results) == len(rows),
                        peak_device_mib=peaks)
            report["models"][candidate.key] = info
            report["complete"] = len(runs) == len(CANDIDATES) and all(m["complete"] for m in report["models"].values())
            write_reports(folder, report, paths, rows, runs)
            if self.stopped.is_set():
                break
        return folder


def write_reports(folder, report, paths, rows, runs):
    meta = folder / "metrics.json.tmp"
    meta.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (folder / "predictions.csv.tmp").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        fields = ("predicted", "status", "ms", "answer")
        writer.writerow(["image", "expected", *[f"{m.key}_{f}" for m in CANDIDATES for f in fields]])
        for i, (path, (_, expected)) in enumerate(zip(paths, rows)):
            cells = []
            for model in CANDIDATES:
                result = runs.get(model.key, [])
                cells.extend(result[i][f] if i < len(result) else "" for f in fields)
            writer.writerow([path, expected, *cells])
    (folder / "predictions.csv.tmp").replace(folder / "predictions.csv")
    meta.replace(folder / "metrics.json")
