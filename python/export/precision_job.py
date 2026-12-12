"""Run the desktop CPU comparison as a cancellable local worker job."""

from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

from export.precision_benchmark import DEFAULT_STAGE_TIMEOUT, parse_thread_counts, run_desktop_benchmark
from export.precision_report import save_report


def _path(payload, key, label, *, file=False, required=False):
    supplied = payload.get(key)
    if supplied in (None, "") and not required:
        return None
    if not isinstance(supplied, str) or not Path(supplied).is_absolute():
        raise ValueError(f"{label} 전체 경로를 지정하세요.")
    path = Path(supplied).resolve()
    valid = (path.suffix.lower() == ".json" and path.is_file()) if file else path.is_dir()
    if not valid:
        raise ValueError(f"{label} 경로를 확인하세요: {path}")
    return str(path)


def _count(payload, key, minimum, maximum, default):
    value = payload.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} 값은 {minimum}~{maximum} 사이의 정수여야 합니다.")
    return value


def _options(payload):
    counts = payload.get("thread_counts", "4")
    if isinstance(counts, (list, tuple)):
        if any(type(value) is not int for value in counts):
            raise ValueError("CPU 스레드 수는 정수여야 합니다.")
        counts = ",".join(map(str, counts))
    if not isinstance(counts, str):
        raise ValueError("CPU 스레드 수를 지정하세요.")
    backends = payload.get("backends", ["onnxruntime"])
    if (not isinstance(backends, (list, tuple)) or not backends
            or any(name not in ("onnxruntime", "openvino") for name in backends)):
        raise ValueError("ONNX Runtime 또는 OpenVINO CPU 실행기를 선택하세요.")

    options = {
        "fp32_path": _path(payload, "fp32_path", "FP32 ONNX 배포 JSON", file=True, required=True),
        "image_dir": _path(payload, "image_dir", "시험 이미지 폴더", required=True),
        "mask_dir": _path(payload, "mask_dir", "시험 정답 마스크 폴더"),
        "thread_counts": parse_thread_counts(counts),
        "backends": tuple(dict.fromkeys(backends)),
        "image_count": _count(payload, "image_count", 1, 100, 5),
        "repeats": _count(payload, "repeats", 1, 30, 2),
        "warmup": _count(payload, "warmup", 0, 20, 2),
        "stage_timeout": _count(payload, "stage_timeout", 5, 600, DEFAULT_STAGE_TIMEOUT),
    }
    for precision in ("fp16", "int8", "ramp"):
        flag, model = f"run_{precision}", f"{precision}_path"
        enabled = payload.get(flag, False)
        if type(enabled) is not bool:
            raise ValueError(f"{flag} 값은 true 또는 false여야 합니다.")
        options[flag] = enabled
        options[model] = _path(payload, model, f"{precision.upper()} ONNX 배포 JSON", file=True) if enabled else None

    generate_int8 = options["run_int8"] and not options["int8_path"]
    generate_ramp = options["run_ramp"] and not options["ramp_path"]
    if generate_int8 or generate_ramp:
        options["calibration_dir"] = _path(payload, "calibration_dir", "보정 이미지 폴더")
    if generate_ramp:
        if not options["calibration_dir"]:
            raise ValueError("기존 RAMP JSON 또는 시험 영상과 별도의 보정 이미지 폴더를 선택하세요.")
        options["sensitivity_dir"] = _path(payload, "sensitivity_dir", "RAMP 민감도 이미지 폴더")
        options["sensitivity_mask_dir"] = _path(payload, "sensitivity_mask_dir", "RAMP 민감도 정답 마스크 폴더")
    return options


def _workspace_parent(job_directory):
    """Each comparison child uses this directory as TEMP, including ORT's native shape inference."""
    import os

    job = str(Path(job_directory).absolute())
    # Leave room for nested calibration, graph and profiler filenames.
    if job.isascii() and len(job) <= 120:
        return job
    root = gettempdir()
    if os.name == "nt" and (not root.isascii() or len(root) > 120):
        # User profiles can contain non-ASCII characters. Prefer the short
        # alias of the same private TEMP when the filesystem provides one.
        import ctypes
        short = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetShortPathNameW(root, short, len(short))
        if 0 < length < len(short) and short.value.isascii():
            return short.value
    return root


def precision_benchmark(context, payload):
    options = _options(payload)
    rows = []

    def log(text):
        context.emit("log_message", [text])

    def record(row):
        rows.append(row)
        context.emit("precision_row", [row])
        if row["status"] != "완료":
            log(f"{row['backend']} · {row['precision']} · {row['status']} · {row.get('detail', '')}")

    failure = ""
    try:
        with TemporaryDirectory(prefix="precision-", dir=_workspace_parent(context.directory)) as workspace:
            run_desktop_benchmark(options, workspace, log=log, on_row=record, cancelled=context.cancelled)
    except Exception as error:
        failure = str(error) or type(error).__name__
        if not context.cancelled():
            log("정밀도 비교 실패 · " + failure)

    passed = sum(row["status"] == "완료" for row in rows)
    failed = len(rows) - passed
    if context.cancelled():
        status, state, failure = "cancelled", "측정 중단", ""
    elif failure:
        status, state = "failed", "측정 실패 · " + failure
    elif not any(row["precision"] == "FP32" and row["status"] == "완료" for row in rows):
        detail = next((row.get("detail") for row in rows if row["precision"] == "FP32" and row.get("detail")), "")
        failure = "완료된 FP32 측정이 없습니다." + (f" {detail}" if detail else "")
        status, state = "failed", "측정 실패 · " + failure
    elif failed:
        status, state = "completed", f"완료 {passed}개 · 실패 {failed}개"
    else:
        status, state = "completed", "측정 완료"

    report_path = None
    try:
        report_path = str(save_report(options["fp32_path"], rows, options, state))
        log("비교 보고서 저장 · " + report_path)
        context.emit("precision_report", [report_path])
    except (OSError, ValueError) as error:
        report_failure = f"비교 보고서 저장 실패 · {error}"
        log(report_failure)
        if status != "cancelled":
            status = "failed"
            failure = f"{failure} · {report_failure}" if failure else report_failure

    return {
        "status": status,
        "error": failure,
        "output": {"rows": rows, "report_path": report_path, "passed_count": passed, "failed_count": failed},
    }
