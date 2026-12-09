"""Representative operator timings from a separate session, outside the latency benchmark."""

from collections import Counter
import json
from pathlib import Path

from export.precision_benchmark import _Runner


def _ort_times(session):
    path = Path(session.end_profiling())
    try:
        events = json.loads(path.read_text(encoding="utf-8"))
    finally:
        path.unlink(missing_ok=True)
    runs = [event for event in events if event.get("name") == "model_run"]
    if not runs:
        raise ValueError("ONNX Runtime 프로파일에 실행 구간이 없습니다.")
    last = max(runs, key=lambda e: e["ts"])
    times = Counter()
    for event in events:
        if (event.get("cat") == "Node" and event.get("name", "").endswith("_kernel_time")
                and last["ts"] <= event["ts"] < last["ts"] + last["dur"]):
            times[event["args"]["op_name"]] += event["dur"] / 1000
    return times


def _openvino_times(session):
    times = Counter()
    for info in session.request.get_profiling_info():
        if info.status.name == "EXECUTED":
            times[f"{info.node_type} ({info.exec_type})"] += info.real_time.total_seconds() * 1000
    return times


class _ProfileComplete(Exception):
    """The first call of every graph in the deployment has been sampled."""


class _ProfileRunner(_Runner):
    def run(self, names, feed, *, session=None):
        runtime = self.session if session is None else session
        runtime.run(names, feed)  # warm this exact shape, independently of the timed session
        output = runtime.run(names, feed)
        if self.decoder is None or runtime is self.decoder:
            raise _ProfileComplete
        return output  # SAM2 passes the measured encoder output into its decoder.


def profile_first_input(path, cfg, threads, backend, image, workspace, *, progress):
    runner = _ProfileRunner(path, cfg, threads, backend, profile_dir=workspace)
    progress(f"연산 분석 · {image.name} · 첫 입력 워밍업 및 측정")
    try:
        runner.predict(image)
    except _ProfileComplete:
        pass
    times = Counter()
    read = _ort_times if backend == "onnxruntime" else _openvino_times
    for session in (runner.session, runner.decoder):
        if session is not None:
            times.update(read(session))
    if not times or sum(times.values()) <= 0:
        raise ValueError("실행기가 연산별 소요 시간을 제공하지 않았습니다.")
    return dict(times.most_common())
