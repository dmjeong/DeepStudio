"""Expose native desktop views for the existing synthesis and learned generation stores."""
from __future__ import annotations

import base64
import binascii
from pathlib import Path

import numpy as np
from PIL import Image

from gen.datagen_store import DataGenStore, generation_checkpoint, mutate
from gen.segmentation_synthesis import POLICIES, default_policy
from gen.segmentation_synthesis_store import SynthesisStore, format_analysis_report
from webapp.locking import exclusive_file
from webapp.storage import restore_project


def _short(record, keys):
    return {key: record.get(key) for key in keys}


def _profile(profile):
    counts = {}
    for donor in profile["donors"]:
        split = counts.setdefault(donor["split"], {})
        cid = str(donor["class_id"])
        split[cid] = split.get(cid, 0) + 1
    return {
        **_short(profile, ("id", "created", "classes", "policies", "include_unlabelled", "notes")),
        "counts": counts,
        "diagnostic": format_analysis_report(profile["analysis"]) if profile.get("analysis") else "",
    }


def _store_path(store, path):
    path = Path(path).resolve()
    if not path.is_relative_to(store.root.resolve()) or not path.is_file():
        raise ValueError("생성 저장소에 파일이 없습니다.")
    return str(path)


def _mask_indices(path, *, binary=False):
    with Image.open(path) as mask:
        pixels = np.array(mask.convert("L") if binary else mask)
    if pixels.dtype != np.uint8 or pixels.ndim != 2:
        raise ValueError("8비트 단일 채널 정답 마스크가 필요합니다.")
    if binary:
        pixels = (pixels > 127).astype(np.uint8)
    return {
        "width": int(pixels.shape[1]), "height": int(pixels.shape[0]),
        "indices_b64": base64.b64encode(pixels.tobytes()).decode("ascii"),
    }


def _decode_mask(encoded, expected_shape):
    if not isinstance(encoded, str):
        raise ValueError("검수 마스크 형식 오류")
    expected_size = expected_shape[0] * expected_shape[1]
    if len(encoded) != ((expected_size + 2) // 3) * 4:
        raise ValueError("검수 마스크 크기가 원본과 다릅니다.")
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise ValueError("검수 마스크 형식 오류") from exc
    if len(decoded) != expected_size:
        raise ValueError("검수 마스크 크기가 원본과 다릅니다.")
    return np.frombuffer(decoded, dtype=np.uint8).reshape(expected_shape)


def _batch(store, identifier):
    batch = store.load("batches", identifier)
    return {**_short(batch, ("id", "created", "split", "classes", "profile_id", "failures")),
            "samples": [_short(row, ("id", "class_id", "policy", "status", "revision")) for row in batch["samples"]]}


def _selected(store, batch_id, sample_id):
    folder = store.directory("batches", batch_id)
    batch = store.load("batches", batch_id)
    row = next((value for value in batch["samples"] if value["id"] == sample_id), None)
    if row is None:
        raise ValueError("선택한 생성 후보가 없습니다.")
    return folder, batch, row


def synthesis_page(bridge, data):
    project = bridge._load_project(data.get("project_path"))
    store = SynthesisStore(project)
    action = data.get("action")
    if action == "state":
        last_error = ""
        for job in bridge.manager.list(project_path=str(project._active_filepath), limit=30):
            if job["kind"] != "seg_synthesis" or job["status"] not in {"completed", "failed"}:
                continue
            report = job.get("output", {}).get("analysis")
            if report:
                last_error = format_analysis_report(report) if job["status"] == "failed" else ""
                break
        return {
            "classes": [{"id": index, "name": name, "default_policy": default_policy(name)}
                        for index, name in enumerate(project.data.class_names) if index > 0],
            "policies": POLICIES,
            "profiles": [{**_short(row, ("id", "created")), "donors": len(row["donors"])}
                         for row in store.list("profiles")],
            "batches": [{**_short(row, ("id", "created", "split")), "samples": len(row["samples"])}
                        for row in store.list("batches")],
            "diagnostic": last_error,
        }
    if action == "profile":
        return _profile(store.load("profiles", data["profile_id"]))
    if action == "batch":
        return _batch(store, data["batch_id"])
    if action == "sample":
        folder, batch, row = _selected(store, data["batch_id"], data["sample_id"])
        files = {key: str(store.file(folder, row[key]))
                 for key in ("image", "original", "reference", "mask", "changed")}
        return {**_short(row, ("id", "class_id", "policy", "status", "revision", "recipe")),
                "label": batch["classes"][row["class_id"]], "paths": files, "classes": batch["classes"],
                **_mask_indices(files["mask"])}
    if action == "review":
        status, revision = data.get("status"), data.get("revision")
        if type(revision) is not int or revision < 0:
            raise ValueError("현재 후보의 검수 버전을 새로 읽으세요.")
        bridge.manager.require_idle("seg_synthesis", {})
        with exclusive_file(bridge.manager.root / "compute.lock"):
            folder, _, row = _selected(store, data["batch_id"], data["sample_id"])
            mask = None
            if data.get("indices_b64") is not None:
                with Image.open(store.file(folder, row["mask"])) as current:
                    shape = (current.height, current.width)
                mask = _decode_mask(data["indices_b64"], shape)
            updated = store.review(data["batch_id"], data["sample_id"], status,
                                   mask=mask, expected_revision=revision)
        return _short(updated, ("id", "status", "revision"))
    raise ValueError("정답 기반 합성 화면 요청 오류")


def learned_generation(bridge, data):
    project = bridge._load_project(data.get("project_path"))
    store = DataGenStore(project)
    action = data.get("action")
    if action == "state":
        state = store.state()
        return {
            "classes": project.data.class_names,
            "items": state["items"],
            "images": [_short(row, ("id", "item_id", "source", "role", "split", "group"))
                       for row in state["images"]],
            "datasets": [{**_short(row, ("id", "item_id", "created_at")), "image_count": len(row["images"])}
                         for row in state["datasets"]],
            "models": [{**_short(row, ("id", "item_id", "created_at", "status")),
                        "can_generate": generation_checkpoint(row) is not None,
                        "checkpoints": [_short(check, ("id", "step", "epoch", "train_loss", "val_loss",
                                                       "val_defect_loss", "val_background_loss"))
                                        for check in row["checkpoints"]]} for row in state["models"]],
            "samples": [_short(row, ("id", "item_id", "seed", "review")) for row in state["samples"]],
            "settings": state.get("settings") or {},
        }
    if action == "image":
        key = data["image_id"]
        row = next((value for value in store.state()["images"] if value["id"] == key), None)
        if row is None:
            raise ValueError("이미지 자료가 없습니다.")
        image = _store_path(store, store.file("images", key))
        mask = _mask_indices(_store_path(store, store.file("images", key, "mask")), binary=True) if row["mask"] else None
        return {"image": image, **_short(row, ("id", "width", "height")), "mask": mask}
    if action == "sample":
        key = data["sample_id"]
        row = store.record("samples", key)
        masks = ["allowed", "requested", "changed"]
        if row["review"]["mask"]:
            masks.append("reviewed")
        current = "reviewed" if "reviewed" in masks else "requested"
        paths = {kind: _store_path(store, store.file("samples", key, kind))
                 for kind in ("original", "image", *masks)}
        return {**_short(row, ("id", "item_id", "class_name", "review", "crop_box")),
                "paths": paths, "mask": _mask_indices(paths[current], binary=True)}
    raise ValueError("학습형 불량 생성 화면 요청 오류")


def datagen_manage(context, data):
    if context.cancelled():
        return {"status": "cancelled"}
    values = data.get("values")
    if not isinstance(values, dict):
        raise ValueError("학습형 불량 생성 요청 형식 오류")
    action = data.get("action")
    if action == "import":
        folder, masks = values.get("folder"), values.get("masks")
        if not isinstance(folder, str) or not Path(folder).is_absolute() or not Path(folder).is_dir():
            raise ValueError("가져올 이미지의 로컬 폴더를 선택하세요.")
        if masks and (not isinstance(masks, str) or not Path(masks).is_absolute() or not Path(masks).is_dir()):
            raise ValueError("같은 이름의 정답 마스크가 있는 로컬 폴더를 선택하세요.")
    if action == "publish":
        output = values.get("output")
        if not isinstance(output, str) or not Path(output).is_absolute():
            raise ValueError("저장할 학습용 데이터 폴더의 전체 경로를 선택하세요.")
    result = mutate(restore_project(data["project"]), action, values)
    return {"status": "completed", "output": {"result": result}}
