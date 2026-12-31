"""Exercise the selected DeepStudio training runtime and the CPU deployment path."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import uuid


def active_runtime(root, device, evidence):
    """Read the existing selection. Do not install or switch runtimes."""
    if Path(__file__).resolve() == root / "desktop/scripts/wpf_acceptance.py":
        if device != "cpu":
            raise RuntimeError("소스 검증은 --device cpu 전용입니다. GPU 검증은 설치본에서 실행하세요.")
        evidence["runtime"] = "source-cpu"
        return Path(sys.executable).absolute()
    if sys.platform != "win32" or not sys.flags.isolated:
        raise RuntimeError("설치 폴더의 Verify-Workstation.cmd로 실행하세요.")
    sys.path.insert(0, str(root))
    import wpf_runtime

    return installed_runtime(root, device, evidence, wpf_runtime)


def installed_runtime(root, device, evidence, wpf_runtime):
    cache = root.parent / "Accelerators" / root.name
    if not (cache / "selected.json").is_file():
        raise RuntimeError("먼저 앱을 실행하고 실행 환경을 준비하세요.")
    with wpf_runtime.setup_lock(cache):
        selection = json.loads((cache / "selected.json").read_bytes())
        digest = wpf_runtime.sha256(root / "release-manifest.json")
        if selection["release"] != digest:
            raise RuntimeError("앱 버전이 바뀌었습니다. 먼저 앱을 열어 실행 환경을 확인하세요.")
        name = selection["name"]
        evidence.update(release_sha256=digest, runtime=name)
        if (device == "cpu") != (name == wpf_runtime.CPU):
            raise RuntimeError(f"선택된 환경 {name}과 요청 장치 {device}가 다릅니다. 앱에서 환경을 확인하세요.")
        exe = wpf_runtime.executable(root, cache, name)
        if not exe.is_file():
            raise RuntimeError("선택한 실행 환경이 없습니다. 앱에서 실행 환경을 복구하세요.")
        if device != "cpu":
            evidence["gpus"] = wpf_runtime.hardware()
        evidence["probe"] = wpf_runtime.runtime_probe(exe, root, device != "cpu")
        if device != "cpu":
            probe = subprocess.run([str(exe), "-I", "-B", "-X", "utf8", "-c",
                "import json, sys, torch; p = torch.cuda.get_device_properties(int(sys.argv[1])); "
                "print(json.dumps(dict(name=p.name, uuid=str(getattr(p,'uuid','')), "
                "total_bytes=p.total_memory, capability=[p.major,p.minor])))", device.split(":")[1]],
                cwd=root, text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=60)
            if probe.returncode:
                raise RuntimeError(f"{device} 사용 불가. {probe.stderr[-500:]}")
            evidence["selected_gpu"] = json.loads(probe.stdout)
        return exe


def validate(result, models, device, selected_gpu=None):
    rows = result["models"]
    if sorted(result["selected"]) != sorted(models) or sorted(row["model_id"] for row in rows) != sorted(models):
        raise RuntimeError("요청한 모델과 실행 결과가 다릅니다.")
    for row in rows:
        if row["status"] != "passed":
            raise RuntimeError(f'{row["model_id"]} / {row["stage"]} / {row.get("error", "")}')
        if any(row[stage]["status"] != "passed" for stage in
               ("train", "checkpoint_inference", "export", "onnx_inference")):
            raise RuntimeError("학습·추론·ONNX 단계가 모두 통과하지 못했습니다.")
        actual = row["train"]["runtime"]
        if actual.get("device") != device or actual.get("error"):
            raise RuntimeError(f'요청 장치 {device}와 실제 학습 장치 {actual.get("device")} 확인 실패')
        if device != "cpu" and not (actual.get("cuda_available") is True and actual.get("backward_checked") is True
                                    and actual.get("name") and actual["name"] == (selected_gpu or {}).get("name")):
            raise RuntimeError("CUDA 장치 또는 역전파 확인 실패")


def run(root, work, args, evidence):
    print(f"실행 환경 확인 중 · {args.device}", flush=True)
    exe = active_runtime(root, args.device, evidence)
    report = work / "models.json"
    cmd = [str(exe), "-I", "-B", "-X", "utf8", str(root / "tools/verify_wpf_models.py"),
           "--device", args.device, "--scratch", str(work), "--report", str(report)]
    for model in evidence["models_requested"]:
        cmd.extend(("--model", model))
    if args.pretrained:
        cmd.append("--pretrained")
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "MLFLOW_EXPERIMENT_ID", "MLFLOW_RUN_ID", "MLFLOW_REGISTRY_URI"):
        env.pop(key, None)
    env.update(TEMP=str(work), TMP=str(work), TMPDIR=str(work), PYTHONDONTWRITEBYTECODE="1",
               TORCH_HOME=str(work / "torch"), HF_HOME=str(work / "hf"), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PIP_NO_INDEX="1", MLFLOW_DISABLE_TELEMETRY="true",
               MPLCONFIGDIR=str(work / "mpl"), MLFLOW_TRACKING_URI=(work / "mlruns").as_uri(),
               DEEPSTUDIO_STATE_DIR=str(work / "state"), DEEP_STUDIO_MODEL_ROOT=str(work / "packs"),
               DEEPSTUDIO_ACCEPTANCE_OFFLINE="1", DVS_BUILTIN_ASSETS_DIR=str(root / "gui/builtin_assets"))
    if not args.pretrained:
        env["DVS_USER_WEIGHTS_DIR"] = str(work / "weights")
    evidence["stage"] = "models"
    print(f'학습 → 체크포인트 추론 → FP32 ONNX 내보내기 → ONNX 추론 · {", ".join(evidence["models_requested"])}', flush=True)
    completed = subprocess.run(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace")
    if report.exists():
        evidence["verification"] = json.loads(report.read_bytes())
    if completed.returncode or not report.exists():
        raise RuntimeError(completed.stdout[-2000:] or f"검증 프로세스 종료 코드 {completed.returncode}")
    validate(evidence["verification"], evidence["models_requested"], args.device, evidence.get("selected_gpu"))
    if "release_sha256" in evidence:
        marker = root.parent / "Accelerators" / root.name / "selected.json"
        selected = json.loads(marker.read_bytes())
        if selected["release"] != evidence["release_sha256"] or selected["name"] != evidence["runtime"]:
            raise RuntimeError("검증 도중 앱의 실행 환경이 바뀌었습니다. 다시 검사하세요.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="Exact desktop model ID, repeatable. Default unet_lite.")
    parser.add_argument("--device", default="cuda:0", help="cuda:0, cuda:1, ... or explicit cpu.")
    parser.add_argument("--pretrained", action="store_true", help="Use locally installed assets if supported.")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve()
    root = here.parents[2] if here.parent.parts[-2:] == ("desktop", "scripts") else here.parent
    stamp = datetime.now(timezone.utc)
    base = Path(os.getenv("LOCALAPPDATA", Path.home())) / "DeepStudio WPF" / "Acceptance"
    target = args.report or base / f'{stamp:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}.json'
    if target.suffix.lower() != ".json":
        parser.error("--report 경로는 .json 파일이어야 합니다.")
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"검증 기록 {target}", flush=True)
    evidence = dict(started_utc=stamp.isoformat(), device=args.device, inference_device="cpu",
                    models_requested=args.model or ["unet_lite"], pretrained_requested=args.pretrained,
                    status="running", stage="runtime", cleanup=False)
    def save():
        tmp = target.with_name(f".{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
    started = time.monotonic()
    scratch = None
    save()
    try:
        if not re.fullmatch(r"cpu|cuda:(0|[1-9][0-9]*)", args.device):
            raise ValueError("--device cpu 또는 --device cuda:0 형식으로 입력하세요.")
        if len(set(evidence["models_requested"])) != len(evidence["models_requested"]):
            raise ValueError("같은 모델을 두 번 선택했습니다.")
        with tempfile.TemporaryDirectory(prefix="dvs-qa-") as scratch:
            run(root, Path(scratch).resolve(), args, evidence)
            evidence["stage"] = "cleanup"
        evidence.update(status="passed", stage="complete")
    except Exception as exc:
        evidence.update(status="failed", error=str(exc))
    finally:
        evidence["cleanup"] = scratch is None or not Path(scratch).exists()
        evidence["seconds"] = round(time.monotonic() - started, 3)
        save()
    print(evidence["status"], evidence.get("error", ""))
    return int(evidence["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
