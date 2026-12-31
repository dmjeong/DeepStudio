"""Project-local, content-addressed training inputs and replay contracts.

Only the worker hashes data. The RPC thread validates recipe selections without
opening checkpoints, importing torch, or starting work outside the job manager.
"""
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
from pathlib import Path
import secrets
import sys
from time import perf_counter

from core.class_management import IMAGE_EXTENSIONS, SPLITS, _plain_path, _walk_files
from core.dataset_editor import split_root
from core.training_journal import analysis_history
from core.version import APP_VERSION
from webapp.storage import digest, read_json, write_json

from .experiment_origins import audit_origins, identity


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def manifest(project):
    """Relative names include class folders. Hash masks, labels and split membership too."""
    root = Path(project.data.root)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("학습 데이터 폴더가 없습니다.")
    files, counts, owners, overlaps = [], {}, {}, set()
    groups_path = _plain_path(root / "experiment_groups.json")
    groups = read_json(groups_path) if groups_path.is_file() else {}
    if not isinstance(groups, dict):
        raise ValueError("experiment_groups.json은 분할/상대경로별 그룹 목록이어야 합니다.")
    required = []
    if "required" in groups:
        required = groups["required"]
        if (set(groups) != {"required", "groups"} or not isinstance(groups["groups"], dict)
                or not isinstance(required, list) or not required or any(
                    field not in ("lot", "part") for field in required)):
            raise ValueError("필수 그룹은 required에 lot 또는 part, groups에 원본별 값을 지정하세요.")
        groups = groups["groups"]
    group_paths, absolute = set(), {}
    for split in SPLITS:
        if project.task == "anomaly" and split == "val" and project.data.val_dir == project.data.train_dir:
            counts[split] = 0
            continue
        folder = split_root(project, split)
        counts[split] = 0
        def register(kind, identity):
            if identity and owners.setdefault((kind, identity), split) != split:
                overlaps.add(kind)

        for path in _walk_files(folder):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            relative = path.relative_to(folder).as_posix()
            key = split + "/" + relative
            row = {"split": split, "type": "image", "path": relative, "sha256": digest(path)}
            register("동일 파일", row["sha256"])
            absolute[os.path.normcase(os.path.normpath(path))] = row["sha256"]
            if key in groups:
                info = groups[key]
                if not isinstance(info, dict) or not info or any(
                        k not in {"lot", "part", "parent"} or not isinstance(v, str) or not v.strip()
                        for k, v in info.items()):
                    raise ValueError(f"{key}의 lot, part, parent 값은 비어 있지 않은 문자열이어야 합니다.")
                group_paths.add(key)
                row["group"] = info
                for kind, value in info.items():
                    register(kind, identity(value))
            if any(name not in row.get("group", {}) for name in required):
                raise ValueError(f"{key}의 필수 그룹이 누락됐습니다. " + ", ".join(required))
            files.append(row)
            counts[split] += 1
        if project.task in ("segment", "detect", "obb"):
            base = folder.parent.parent if folder.parent.name == "images" else root
            for kind in ("masks", "labels") if project.task == "segment" else ("labels",):
                label_dir = base / kind / split
                for path in _walk_files(label_dir):
                    if path.suffix.lower() in (IMAGE_EXTENSIONS if kind == "masks" else {".txt"}):
                        files.append({"split": split, "type": kind, "path": path.relative_to(label_dir).as_posix(),
                                      "sha256": digest(path)})
    if set(groups) != group_paths:
        raise ValueError("experiment_groups.json에 원본 이미지가 없는 경로가 있습니다.")
    if project.task == "anomaly":
        for path in _walk_files(root / "ground_truth"):
            files.append({"type": "ground_truth", "path": path.relative_to(root).as_posix(), "sha256": digest(path)})
    data = {"schema": 1, "task": project.task, "classes": list(project.data.class_names),
            "val_split": project.data.val_split, "files": files}
    if required:
        data["required"] = sorted(set(required))
    gaps = audit_origins(project, files, absolute, overlaps)
    return {"content": data, "dataset_key": fingerprint(data), "counts": counts, "origin_gaps": gaps[:5],
            "grouped": len(group_paths), "overlaps": sorted(overlaps)}


def selected_run(project, key):
    if not isinstance(key, dict) or set(key) != {"job_id", "run_id"}:
        raise ValueError("실행을 한 개 선택하세요.")
    matches = [run for run in analysis_history(project)[0] if run.run_id == key["run_id"] and
               (run.config_snapshot.get("job_id") or "") == key["job_id"]]
    if len(matches) != 1:
        raise ValueError("프로젝트에서 기준 실행을 확인할 수 없습니다.")
    return matches[0]


def prepare_replay(project, request):
    from .training import MODEL_OPTIONS, apply_training_options
    if not isinstance(request, dict):
        raise ValueError("실험 재실행 설정이 필요합니다.")
    run = selected_run(project, request.get("source"))
    snapshot = run.config_snapshot
    info = snapshot.get("experiment") or {}
    recipe = snapshot.get("requested_config")
    if not recipe or not info.get("dataset_key") or not info.get("stable"):
        raise ValueError("학습 당시 파일·라벨 해시와 요청 설정이 없어 복제할 수 없습니다. 새 학습 기록이 필요합니다.")
    if recipe["task"] != project.task or recipe["data"]["class_names"] != project.data.class_names:
        raise ValueError("기존 실행과 클래스 또는 태스크가 다릅니다.")
    mode = request.get("action")
    if mode == "resume" and run.status != "cancelled":
        raise ValueError("사용자가 중단한 실행을 선택하세요. 완료된 실행은 실험 복제를 사용하세요.")
    options = deepcopy(recipe["training"])
    model = recipe["model"]
    options.update({key: model[key] for key in MODEL_OPTIONS})
    # Custom backbones also depend on dimensions outside the training form.
    for field in ("backbone_channels", "csp_depth", "dropout"):
        if model.get(field) != getattr(project.model, field):
            raise ValueError(f"기존 실행과 모델 구조가 다릅니다. {field} 값을 확인하세요.")
    seed = info["seed"]
    if mode == "resume":
        if (not options["training_mode"].startswith("builtin_") or options["model_id"] == "dinomaly_vits14"
                or not info.get("last_sha256")):
            raise ValueError("분석 탭에서는 난수와 옵티마이저를 저장한 기본 모델의 Last만 이어갈 수 있습니다.")
        if run.epochs_done >= options["epochs"]:
            raise ValueError("목표 에폭을 마쳤습니다. 추가 학습은 학습 화면에서 목표 에폭을 지정하세요.")
        options.update(pretrained_weights=str(Path(run.checkpoint_path).with_name("last.pt")), training_mode="builtin_resume")
    elif options["training_mode"].endswith("_resume"):
        raise ValueError("재개 실행은 최초 실행을 선택해야 처음부터 복제할 수 있습니다.")
    elif mode == "loss":
        seed, loss = request.get("seed"), request.get("loss")
        if (project.task != "segment" or not options["training_mode"].startswith("builtin_")
                or options["model_id"] in {"dinomaly_vits14"} or seed not in (17, 29, 43)
                or type(seed) is not int or loss not in ("ce", "ce_dice")):
            raise ValueError("CE 비교는 CE와 CE+Dice를 지원하는 기본 분할 모델에서만 가능합니다.")
        # Both objectives must select checkpoints by the same task metric.
        options.update(segmentation_loss=loss, selection_metric="mIoU", early_stop_patience=0)
    elif mode != "clone":
        raise ValueError("지원하지 않는 실험 방식입니다.")
    apply_training_options(project, options)
    return {"action": mode, "source": request["source"], "seed": seed, "expected": info,
            "group": str(request.get("group") or "")[:64], "threads": info["threads"]}


def initial_files(project):
    from .training import training_asset_id
    from models.builtin_assets import builtin_asset_path
    cfg = project.training
    sources = {"weights": project.model.pretrained_weights, "teacher": cfg.teacher_checkpoint,
               "bank": cfg.patchcore_weights if project.task == "anomaly" else ""}
    asset = training_asset_id(project, cfg.training_mode)
    if asset:
        sources[asset] = builtin_asset_path(asset, verify=False)
    return {key: digest(path) for key, path in sources.items() if path}


def begin(context, payload, project, runtime):
    import torch
    from train.experiment_state import seed_all
    replay = payload.get("replay_plan") or {}
    expected = replay.get("expected")
    context.emit("log_message", ["학습 원본·라벨·초기 가중치의 내용과 분할을 확인합니다."])
    versioned = manifest(project)
    content = versioned.pop("content")
    if context.training_journal:
        write_json(context.training_journal.directory / "inputs.json", content)
    if versioned["overlaps"]:
        context.emit("log_message", ["분할 간 중복으로 성능 순위·손실 비교를 제한합니다. " + ", ".join(versioned["overlaps"])])
    if versioned["origin_gaps"]:
        context.emit("log_message", ["생성 원본 미확인으로 순위·손실 비교를 제한합니다. experiment_groups.json에 parent를 지정하세요. "
                                     + ", ".join(versioned["origin_gaps"])])
    files = initial_files(project)
    if expected:
        if expected["dataset_key"] != versioned["dataset_key"]:
            raise ValueError("원본·정답·클래스·분할 또는 그룹이 변경됐습니다. 학습 당시 버전을 복원하세요.")
        if replay["action"] == "resume":
            if files.get("weights") != expected["last_sha256"] or files.get("teacher") != expected["files"].get("teacher"):
                raise ValueError("Last 또는 교사 가중치가 변경됐습니다.")
        elif files != expected["files"]:
            raise ValueError("학습 당시의 초기 가중치와 일치하지 않습니다.")
        if replay["action"] == "loss":
            if versioned["origin_gaps"]:
                raise ValueError("손실 비교 전 experiment_groups.json에 생성 이미지의 parent가 필요합니다.")
            if not any(row["type"] in ("masks", "labels") and row["split"] == "test" for row in content["files"]):
                raise ValueError("손실 비교 전에 test 폴더의 정답 마스크 또는 폴리곤을 준비하세요.")
            if versioned["overlaps"] or not all(versioned["counts"].values()):
                raise ValueError("손실 비교에는 중복 없는 train·val·test가 모두 필요합니다. " + ", ".join(versioned["overlaps"]))
    packages = {}
    for package in ("torch", "torchvision", "numpy", "pillow", "onnx", "onnxruntime", "openvino", "timm", "libreyolo", "mlflow"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue
    from core.accelerator import nvidia_devices
    devices = nvidia_devices() if str(runtime.get("device", "")).startswith("cuda") else []
    seed = replay.get("seed", secrets.randbits(31))
    details = {**versioned, "files": files, "seed": seed, "threads": torch.get_num_threads(),
               "action": replay.get("action", "train"), "parent": replay.get("source"), "group": replay.get("group"),
               "studio": APP_VERSION, "python": platform.python_version(), "platform": sys.platform,
               "packages": packages, "device": runtime.get("name"), "drivers": devices, "stable": False}
    if context.training_journal:
        context.training_journal.header["experiment"] = details
        write_json(context.training_journal.directory / "run.json", context.training_journal.header)
    if str(runtime.get("device", "")).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(runtime["device"])
    seed_all(seed)
    return details, perf_counter()


def finish(project, run, details, started, device):
    import torch
    data = dict(details)
    data["seconds"] = perf_counter() - started
    if str(device).startswith("cuda"):
        data["peak_vram_bytes"] = torch.cuda.max_memory_allocated(device)
    if run.checkpoint_path:
        last = Path(run.checkpoint_path).with_name("last.pt")
        if last.is_file():
            data["last_sha256"] = digest(last)
    try:
        data["stable"] = manifest(project)["dataset_key"] == data["dataset_key"]
    except (OSError, ValueError) as error:
        # Preserve a completed model if an external edit destroyed a source.
        data["stable"] = False
        data["changed"] = str(error)
    # Never imply a common validation fold from a folder name, or when the
    # engine creates its own automatic split with unrecorded membership.
    if data["stable"] and data["counts"]["val"] and not data["overlaps"] and not data["origin_gaps"]:
        cfg = project.training
        data["validation_key"] = fingerprint({"data": data["dataset_key"],
            "crop": [cfg.patchcore_crop_width, cfg.patchcore_crop_height] if cfg.patchcore_crop_enabled else None,
            "patch": [cfg.input_size, cfg.patch_scale, cfg.patches_per_image] if cfg.patch_training else None})
    return data
