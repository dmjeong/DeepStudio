"""WPF entry points for local visual-language projects and cancellable jobs."""
from __future__ import annotations

import base64
from dataclasses import asdict
from io import BytesIO
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading

from PIL import Image

from core.class_management import validate_class_name
from vlm.data import EXTENSIONS, messages, read_rgb, save_review_sample
from vlm.models import DEFAULT_MODEL_KEY, MODELS, read_adapter
from vlm.setup_runtime import healthy_runtime, home as runtime_home


SCRIPTS = Path(__file__).resolve().parents[1] / "vlm"


def _path(data, key, *, required=False, file=False, exists=True):
    value = data.get(key)
    if value in (None, "") and not required:
        return None
    if not isinstance(value, str) or not value.strip() or not Path(value).is_absolute():
        raise ValueError(f"{key}: 로컬 파일이나 폴더의 전체 경로를 선택하세요.")
    path = Path(value).resolve()
    if exists and not (path.is_file() if file else path.is_dir()):
        raise ValueError(f"{key}: 경로를 찾을 수 없습니다. {path}")
    return path


def _int(data, key, default, minimum, maximum):
    value = data.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} 입력 범위를 확인하세요 ({minimum}~{maximum}).")
    return value


def _flag(data, key):
    value = data.get(key, False)
    if type(value) is not bool:
        raise ValueError(f"{key} 입력 형식을 확인하세요.")
    return value


def _roi(data):
    value = data.get("roi")
    if value is None or value == []:
        return None
    if not isinstance(value, list) or len(value) != 4 or any(type(x) is not int for x in value):
        raise ValueError("x1, y1, x2, y2를 원본 픽셀 단위 정수로 입력하세요.")
    if not (0 <= value[0] < value[2] and 0 <= value[1] < value[3]):
        raise ValueError("검사 영역의 시작과 끝 좌표를 확인하세요.")
    return tuple(value)


def _classes(data):
    values = data.get("classes")
    if values is None or values == []:
        return None
    if not isinstance(values, list) or any(not isinstance(x, str) or x.startswith("-") for x in values):
        raise ValueError("클래스 이름 목록과 시작 문자를 확인하세요.")
    messages(values, None)
    for value in values:
        validate_class_name(value)
    return values


def _runtime_python():
    override = os.environ.get("DVS_VLM_PYTHON", "").strip()
    return Path(override) if override else runtime_home() / "Scripts" / "python.exe"


def vlm_settings(bridge, data):
    project = bridge._load_project(data["project_path"]) if data.get("project_path") else None
    root = Path(project.project_dir) if project else Path.home() / "Documents" / "DeepStudio VLM"
    data_root = root / "vlm-data"
    classes = []
    if project is not None and project.task == "classify":
        classes = project.data.class_names
        if project.data.train_dir:
            data_root = Path(project.data.train_dir).parent
    output = root / "runs" / "vlm"
    models = []
    for key, spec in MODELS.items():
        found = None
        candidates = [path for path in output.glob(f"model-{key}-*/review.json") if path.is_file()]
        for manifest in sorted(candidates, key=lambda path: path.stat().st_mtime_ns, reverse=True):
            try:
                read_adapter(manifest.parent, key)
            except ValueError:
                continue
            found = str(manifest.parent)
            break
        models.append({"id": key, **asdict(spec), "adapter": found})
    executable = _runtime_python()
    llama_server = shutil.which("llama-server")
    return {"models": models, "default_model": DEFAULT_MODEL_KEY, "data": str(data_root), "output": str(output),
            "classes": classes, "python_path": str(executable), "runtime_present": executable.is_file(),
            "setup_supported": sys.platform == "win32", "llama_server": llama_server}


def vlm_preview(bridge, data):
    source = _path(data, "image", required=True, file=True)
    if source.suffix.lower() not in EXTENSIONS:
        raise ValueError("지원하는 검사 이미지 파일을 선택하세요.")
    # read_rgb applies the same EXIF orientation used by review and saved crops.
    # Bound the RGB preview to 12 MiB before PNG encoding (~16 MiB base64
    # for incompressible pixels, well below the 64 MiB DVW1 payload limit).
    with read_rgb(source) as image, BytesIO() as buffer:
        width, height = image.size
        image.thumbnail((2048, 2048), Image.LANCZOS)
        image.info.clear()
        image.save(buffer, format="PNG", compress_level=1)
        encoded = base64.b64encode(buffer.getbuffer()).decode("ascii")
    return {"width": width, "height": height, "preview_base64": encoded}


def vlm_save_sample(bridge, data):
    label = data.get("label")
    validate_class_name(label)
    root = _path(data, "data", required=True, exists=False)
    image = _path(data, "image", required=True, file=True)
    bridge.manager.require_idle("vlm_job", {})
    from webapp.locking import exclusive_file

    with exclusive_file(bridge.manager.root / "compute.lock"):
        root.mkdir(parents=True, exist_ok=True)
        with exclusive_file(root / ".dvs-vlm-samples.lock"):
            target = save_review_sample(root, data.get("split"), label, image, _roi(data))
    return {"path": str(target)}


def runner_command(data, python):
    action = data.get("action")
    if action not in {"train", "test", "review"}:
        raise ValueError("지원하지 않는 VLM 실행 작업입니다.")
    model = data.get("model")
    if model not in MODELS:
        raise ValueError("VLM 모델을 선택하세요.")
    spec = MODELS[model]
    budget = _int(data, "budget", spec.default_budget, 1, 16384)
    if budget not in spec.budgets:
        raise ValueError("선택한 모델의 이미지 처리량을 확인하세요.")
    bits = _int(data, "bits", 4, 4, 8)
    if bits not in {4, 8}:
        raise ValueError("4비트 또는 8비트를 선택하세요.")
    if action == "train":
        bits = 4
    epochs = _int(data, "epochs", 3, 1, 200)
    args = [str(python), "-I", "-X", "utf8", "-u", str(SCRIPTS / "runner.py"),
            action, "--model", model, "--bits", str(bits), "--image-budget", str(budget), "--epochs", str(epochs)]
    required = action in {"train", "test"}
    dataset = _path(data, "data", required=required) if required or (action == "review" and data.get("data")
                            and not data.get("adapter") and not data.get("classes")) else None
    output = _path(data, "output", required=required, exists=False)
    base = _path(data, "base")
    adapter = _path(data, "adapter") if action != "train" else None
    reference = _path(data, "reference", file=True) if not adapter else None
    for option, value in (("data", dataset), ("output", output), ("base", base), ("adapter", adapter),
                          ("reference", reference)):
        if value:
            args.extend([f"--{option}", str(value)])
    if adapter:
        read_adapter(adapter, model)
    if action != "train" and not adapter and (classes := _classes(data)):
        args.extend(["--classes", *classes])
    if action == "review":
        args.extend(["--image", str(_path(data, "image", required=True, file=True))])
        if (roi := _roi(data)) is not None:
            args.extend(["--roi", *map(str, roi)])
        if _flag(data, "explain"):
            args.append("--explain")
    return args


def _stop_tree(process):
    import psutil

    try:
        parent = psutil.Process(process.pid)
        targets = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for target in targets:
        try:
            target.terminate()
        except psutil.NoSuchProcess:
            continue
    _, remaining = psutil.wait_procs(targets, timeout=2)
    for target in remaining:
        try:
            target.kill()
        except psutil.NoSuchProcess:
            continue


def run_child(context, command, *, allow_download=False):
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "PYLAUNCHER_ALLOW_INSTALL", "PYLAUNCHER_ALWAYS_INSTALL"):
        env.pop(key, None)
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_TELEMETRY="1",
               PYTHON_MANAGER_AUTOMATIC_INSTALL="false")
    if not allow_download:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    output = {}
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace", env=env,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        pending = queue.SimpleQueue()

        def copy_output():
            try:
                for line in child.stdout:
                    pending.put(line.rstrip())
            finally:
                pending.put(None)

        reader = threading.Thread(target=copy_output, daemon=True)
        reader.start()
        while True:
            if context.cancelled():
                _stop_tree(child)
                return {"status": "cancelled", "output": output}
            try:
                line = pending.get(timeout=.2)
            except queue.Empty:
                continue
            if line is None:
                break
            if line:
                context.emit("log_message", [line])
                if line.startswith("RESULT "):
                    output["result_path"] = line[7:]
        while True:
            try:
                code = child.wait(timeout=.2)
                break
            except subprocess.TimeoutExpired:
                if context.cancelled():
                    _stop_tree(child)
                    return {"status": "cancelled", "output": output}
    if code:
        raise RuntimeError(f"VLM 실행이 종료되었습니다 ({code}). 위 작업 로그를 확인하세요.")
    return {"status": "completed", "output": output}


def compare(context, data):
    from vlm.comparison import Comparison

    binary = _path(data, "binary", required=True, file=True)
    if sys.platform == "win32" and binary.name.lower() != "llama-server.exe":
        raise ValueError("Windows용 llama-server.exe를 선택하세요.")
    weights = _path(data, "weights")
    if weights is None and not _flag(data, "allow_download"):
        raise ValueError("로컬 GGUF 폴더를 선택하거나 모델 다운로드를 허용하세요.")
    dataset = _path(data, "data", required=True)
    output = _path(data, "output", required=True, exists=False)
    reference = _path(data, "reference", file=True)
    job = Comparison()
    done = threading.Event()

    def monitor():
        while not done.wait(.2):
            if context.cancelled():
                job.cancel()
                return

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        result = job.run(binary, dataset, output, classes=_classes(data), normal=data.get("normal") or None,
                         weights=weights, reference=reference, roi=_roi(data),
                         log=lambda text: context.emit("log_message", [text]))
    except InterruptedError:
        return {"status": "cancelled"}
    finally:
        done.set()
        thread.join()
    with (result / "metrics.json").open(encoding="utf-8") as stream:
        report = json.load(stream)
    context.emit("vlm_comparison", [report])
    context.emit("log_message", [f"비교 결과 · {result}"])
    return {"status": "cancelled" if context.cancelled() else "completed",
            "output": {"result_path": str(result), "report": report}}


def vlm_job(context, data):
    if context.cancelled():
        return {"status": "cancelled"}
    action = data.get("action")
    if action != "setup" and _flag(data, "allow_download"):
        from .weights import offline_install_root
        if offline_install_root():
            raise ValueError("ASSET-05 · 설치본은 VLM 가중치를 외부에서 받지 않습니다. 다운로드를 해제하고 승인된 로컬 모델 폴더를 선택하세요.")
    if action == "compare":
        return compare(context, data)
    if action == "setup":
        if sys.platform != "win32":
            raise ValueError("VLM 환경 준비에는 Windows x64와 NVIDIA CUDA GPU가 필요합니다.")
        if not _flag(data, "allow_download"):
            raise ValueError("VLM 환경 준비에 필요한 Python 패키지 다운로드를 허용하세요.")
        supplied = _path(data, "setup_python", file=True)
        python = supplied or _find_setup_python()
        if python is None:
            raise ValueError("가상환경을 만들 수 있는 Windows x64 Python 3.11 실행 파일을 선택하세요.")
        return run_child(context, [str(python), "-I", "-X", "utf8", "-u", str(SCRIPTS / "setup_runtime.py")],
                         allow_download=True)
    python = _runtime_python()
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Windows NVIDIA VLM 전용 환경을 준비하거나 DVS_VLM_PYTHON 경로를 확인하세요.")
    return run_child(context, runner_command(data, python), allow_download=_flag(data, "allow_download"))


def _find_setup_python():
    preferred = [runtime_home() / "Scripts" / "python.exe", Path(sys.executable).with_name("python.exe")]
    for env, parts in (("LOCALAPPDATA", ("Programs", "Python", "Python311")), ("ProgramFiles", ("Python311",))):
        if os.environ.get(env):
            preferred.append(Path(os.environ[env]).joinpath(*parts, "python.exe"))
    for name in ("python3.11", "python"):
        path = shutil.which(name)
        if path and Path(path).parent.name.lower() != "windowsapps":
            preferred.append(Path(path))
    return next((candidate for candidate in dict.fromkeys(preferred) if healthy_runtime(candidate)), None)
