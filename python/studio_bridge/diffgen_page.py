"""Native desktop transport for the project-scoped diffusion generation studio."""
from __future__ import annotations

import base64
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

import numpy as np

from gen.diffgen.publish import load_batch, publish, published_in, set_status
from gen.diffgen.workspace import FOLDER, Workspace, read_image, write_png
from webapp.locking import exclusive_file
from webapp.storage import restore_project

from .synthesis_page import _decode_mask


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", value):
        raise ValueError("생성 작업 ID가 올바르지 않습니다.")
    return value


def _stored_file(directory, path):
    candidate = (directory / path).resolve()
    if not candidate.is_relative_to(directory.resolve()) or not candidate.is_file():
        raise ValueError("생성 작업 공간에 파일이 없습니다.")
    return str(candidate)


def _entry(workspace, image_id):
    try:
        return workspace.find(image_id)
    except KeyError as exc:
        raise ValueError("작업 공간에 선택한 이미지가 없습니다.") from exc


def diffgen_page(bridge, data):
    project = bridge._load_project(data.get("project_path"))
    workspace = Workspace.for_project(project)
    action = data.get("action")
    if action == "state":
        runs = {path.parent.name: [file.stem for file in sorted(path.parent.glob("*.pt")) if file.name in ("best.pt", "last.pt")]
                for path in sorted((workspace.root / "runs").glob("*/last.pt"), reverse=True)}
        batches = [path.parent.name for path in sorted((workspace.root / "batches").glob("*/batch.json"), reverse=True)]
        return {"images": workspace.images, "classes": workspace.classes, "image_classes": workspace.image_classes,
                "summary": workspace.summary(), "runs": runs, "batches": batches}

    if action == "label":
        entry = _entry(workspace, data.get("image_id"))
        image = read_image(entry["path"])
        mask = workspace.read_label(entry, image.shape)
        if mask.shape != image.shape[:2] or mask.dtype != np.uint8:
            raise ValueError("8비트 정답 마스크의 크기가 원본과 다릅니다.")
        return {"image": entry["path"], "width": image.shape[1], "height": image.shape[0],
                "indices_b64": base64.b64encode(mask.tobytes()).decode("ascii")}

    if action == "batch":
        folder = workspace.root / "batches" / _identifier(data.get("batch"))
        batch = load_batch(folder)
        return {"classes": batch["classes"], "items": [
            {**item, "image": _stored_file(folder, item["image"]), "mask": _stored_file(folder, item["mask"]),
             "already_published": published_in(item, project)}
            for item in batch["items"]]}
    raise ValueError("확산 생성 조회 종류가 올바르지 않습니다.")


@contextmanager
def _locked_workspace(project):
    root = Path(project.project_dir) / FOLDER
    with exclusive_file(root / "workspace.lock"):
        yield Workspace(root)


def gen_studio_manage(context, payload):
    project = restore_project(payload["project"])
    action = payload.get("operation")
    output = {}
    with _locked_workspace(project) as workspace:
        if action == "import":
            from core.annotation_journal import project_edit_lock, recover_pending

            with project_edit_lock(project):
                recover_pending(project)
                output["count"] = workspace.import_project(project)
        elif action == "folder":
            output["count"] = workspace.add_folder(payload["folder"], split=payload["split"],
                                                   image_class=payload.get("image_class"))
        elif action == "add_class":
            output["id"] = workspace.add_class(payload["name"])
        elif action == "save_label":
            entry = _entry(workspace, payload["image_id"])
            image = read_image(entry["path"])
            workspace.save_label(entry["id"], _decode_mask(payload["indices_b64"], image.shape[:2]))
        elif action == "split":
            workspace.set_split(payload["ids"], payload["split"])
        elif action == "remove":
            workspace.remove(payload["ids"])
        elif action in {"review", "publish"}:
            folder = workspace.root / "batches" / _identifier(payload["batch"])
            if action == "review":
                set_status(folder, payload["ids"], payload["status"])
            else:
                approved = {item["id"] for item in load_batch(folder)["items"] if item["status"] == "approved"}
                if not set(payload["ids"]).issubset(approved):
                    raise ValueError("승인한 이미지만 프로젝트에 추가할 수 있습니다.")
                output["paths"] = [str(path) for path in publish(folder, project, payload["ids"], split=payload["split"])]
        else:
            raise ValueError("확산 생성 작업 종류가 올바르지 않습니다.")
    return {"status": "completed", "output": output}


def _callbacks(context):
    last = 0.0

    def progress(done, total):
        nonlocal last
        now = time.monotonic()
        if done >= total or now - last >= 0.25:
            last = now
            context.emit("progress_updated", [int(done), int(total)])

    return {"cancelled": context.cancelled, "progress": progress,
            "log": lambda message: context.emit("log_message", [message])}


def _configure_cpu(payload):
    import torch

    torch.set_num_threads(int(payload.get("threads", max(1, min(4, os.cpu_count() or 1)))))


def gen_studio_train(context, payload):
    from gen.diffgen.train import train

    _configure_cpu(payload)
    project = restore_project(payload["project"])
    settings = payload.get("settings") or {}
    with _locked_workspace(project) as workspace:
        run_dir = workspace.root / "runs" / _identifier(payload["run"])
        if (run_dir / "last.pt").exists() and not settings.get("resume"):
            raise ValueError("이 실행 이름은 사용 중입니다. 이어 학습하거나 새 이름을 사용하세요.")
        try:
            best = train(workspace, run_dir, settings, **_callbacks(context), event=context.emit)
        except InterruptedError:
            return {"status": "cancelled", "output": {"run": str(run_dir)}}
    return {"status": "completed", "output": {"run": str(run_dir), "best": str(best)}}


def gen_studio_generate(context, payload):
    from gen.diffgen.generate import run_generation

    _configure_cpu(payload)
    project = restore_project(payload["project"])
    model = payload.get("model")
    if model is None:
        model = f'{_identifier(payload["run"])}/best.pt'
    request = dict(payload["request"])
    drawn = request.pop("drawn", None)
    if isinstance(drawn, dict):
        drawn = [drawn]
    with _locked_workspace(project) as workspace:
        model = _stored_file(workspace.root / "runs", model)
        if Path(model).name != "best.pt":
            raise ValueError("확산 생성 모델은 작업 공간의 best.pt를 선택하세요.")
        scope = TemporaryDirectory(prefix="dvs-diffgen-") if drawn else nullcontext()
        with scope as temporary:
            if drawn:
                regions = []
                classes = workspace.classes
                for index, row in enumerate(drawn):
                    shape = read_image(row["base"]).shape[:2]
                    indices = _decode_mask(row["indices_b64"], shape)
                    for value in np.unique(indices):
                        if value == 0:
                            continue
                        if value > len(classes):
                            raise ValueError("생성 영역에 등록되지 않은 불량 클래스가 있습니다.")
                        path = Path(temporary) / f"{index}-{value}.png"
                        write_png(path, (indices == value).astype(np.uint8) * 255)
                        regions.append({"base": row["base"], "mask": str(path), "class": classes[int(value) - 1]})
                if not regions:
                    raise ValueError("불량을 생성할 영역을 먼저 그리세요.")
                request["regions"] = regions
            try:
                output = run_generation(workspace, model, request, **_callbacks(context))
            except InterruptedError:
                return {"status": "cancelled", "output": {}}
    return {"status": "completed", "output": output}
