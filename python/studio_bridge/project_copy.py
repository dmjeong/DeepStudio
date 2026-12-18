"""Snapshot a project folder and publish its independent copy in one rename."""

import ctypes
from dataclasses import asdict
import errno
import json
import os
from pathlib import Path
import shutil
import stat
import sys
from tempfile import TemporaryDirectory

from core.annotation_journal import journal_paths, project_edit_lock
from core.project import ProjectManager
from webapp.storage import digest, read_json, write_json


def _publish(stage, target):
    # Windows rename rejects an existing destination. POSIX needs an explicit
    # no-replace flag so even an independently created empty folder is safe.
    if os.name == "nt":
        stage.rename(target)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(stage), os.fsencode(target)
    if sys.platform == "darwin":
        result = libc.renamex_np(src, dst, 0x00000004)  # RENAME_EXCL
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "이 파일시스템에서 안전하게 프로젝트를 확정할 수 없습니다.")
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)


def _plain_snapshot(root, cancelled):
    files = {}
    for path in root.rglob("*"):
        if cancelled():
            raise InterruptedError
        info = path.lstat()
        directory = stat.S_ISDIR(info.st_mode)
        reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if reparse or not (directory or stat.S_ISREG(info.st_mode)):
            raise ValueError(f"링크 또는 일반 파일이 아닌 항목은 복사할 수 없습니다: {path.relative_to(root)}")
        files[path.relative_to(root)] = (directory, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
    return files


def _project_document(project, source, stage):
    path = stage / source.name
    document = read_json(path)
    for (owner, key), (loaded, _) in zip(ProjectManager._path_fields(document),
                                        ProjectManager._path_fields(asdict(project)), strict=True):
        value = loaded.get(key)
        if value:
            relative = ProjectManager._relative_inside(value, str(source.parent))
            owner[key] = relative if relative is not None else value
    document.update(schema_version=2, project_dir=".")
    write_json(path, document)
    ProjectManager.load(path)


def _historic_paths(stage, source, destination):
    """Repoint project-local paths that archived training and inference use again."""
    def rebase(value):
        if isinstance(value, dict):
            return {key: rebase(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rebase(item) for item in value]
        if isinstance(value, str) and Path(value).is_absolute():
            relative = ProjectManager._relative_inside(value, str(source.parent))
            if relative is not None:
                return str(destination / relative)
        return value

    from gen.diffgen.workspace import FOLDER, Workspace

    studio = stage / FOLDER
    if (studio / "workspace.json").is_file():
        workspace = Workspace(studio)
        for entry in workspace.images:
            new_path = rebase(entry["path"])
            if new_path == entry["path"]:
                continue
            # Import deduplicates by the hash of the absolute image path.
            # Keep its edited label paired with the new ID after relocation.
            new_id = Workspace._id(new_path)
            if entry.get("mask"):
                old_mask = workspace.label_path(entry).resolve()
                if old_mask.parent != (studio / "labels").resolve():
                    raise ValueError("생성 작업 공간의 라벨 경로가 올바르지 않습니다.")
                new_mask = studio / "labels" / (new_id + ".png")
                if old_mask != new_mask:
                    if new_mask.exists():
                        raise FileExistsError(new_mask)
                    old_mask.rename(new_mask)
                entry["mask"] = "labels/" + new_mask.name
            entry.update(id=new_id, path=new_path)
        workspace.save()

    archived = stage / "inference-runs"
    journals = stage / "training_logs" / source.name
    patterns = ((studio / "batches", "*/batch.json"), (archived, "*/input_manifest.json"), (archived, "*/job.json"),
                (archived, "*/results/[0-9]*.json"), (journals, "*/run.json"), (journals, "*/results.json"))
    for directory, pattern in patterns:
        for path in directory.glob(pattern):
            try:
                previous = read_json(path)
            except ValueError:
                continue  # Retain an already damaged historical record for diagnosis.
            updated = rebase(previous)
            if updated != previous:
                write_json(path, updated)


def copy_project(context, payload):
    source = Path(payload["project"]["filepath"]).resolve(strict=True)
    root = source.parent
    chosen = Path(payload["destination"])
    if not chosen.is_absolute():
        raise ValueError("복사본 폴더의 절대 경로를 지정하세요.")
    ProjectManager.validate_name(chosen.name, "복사본 폴더")
    parent = chosen.parent.resolve(strict=True)
    target = parent / chosen.name
    if any(root.samefile(ancestor) for ancestor in (parent, *parent.parents)):
        raise ValueError("원본 폴더 안에는 복사본을 만들 수 없습니다.")
    if os.path.lexists(target):
        raise FileExistsError(f"복사할 폴더가 이미 있습니다: {target}")

    project = ProjectManager.load(source)
    expected = payload["project_digest"]
    if project._saved_digest != expected:
        raise ValueError("원본 프로젝트가 변경되었습니다. 다시 열고 복사하세요.")
    for key in ("root", "train_dir", "val_dir", "test_dir"):
        value = getattr(project.data, key)
        if value and not Path(value).resolve().is_relative_to(root):
            raise ValueError("데이터셋을 공유하지 않도록 외부 데이터셋을 연결한 프로젝트의 폴더 복사는 지원하지 않습니다.")

    try:
        with project_edit_lock(project), TemporaryDirectory(prefix=".deepstudio-copy-", dir=parent) as temporary:
            if journal_paths(project)[1].exists():
                raise ValueError("복구할 데이터셋 변경 작업이 있습니다. 원본을 다시 열고 복사하세요.")
            stage = Path(temporary) / "project"
            stage.mkdir()
            snapshot = _plain_snapshot(root, context.cancelled)
            count = len(snapshot)
            progress_interval = max(1, count // 100)
            for index, relative in enumerate(sorted(snapshot, key=lambda item: len(item.parts)), 1):
                if context.cancelled():
                    raise InterruptedError
                if snapshot[relative][0]:
                    (stage / relative).mkdir()
                else:
                    shutil.copy2(root / relative, stage / relative, follow_symlinks=False)
                if index % progress_interval == 0 or index == count:
                    context.emit("progress_updated", [index, count])
            if _plain_snapshot(stage, context.cancelled).keys() != snapshot.keys():
                raise OSError("복사 중 파일 목록이 달라졌습니다.")
            _project_document(project, source, stage)
            _historic_paths(stage, source, target)
            if _plain_snapshot(root, context.cancelled) != snapshot or digest(source) != expected:
                raise RuntimeError("복사 중 원본 파일이 변경되었습니다. 작업을 완료한 후 다시 복사하세요.")
            if context.cancelled():
                raise InterruptedError
            _publish(stage, target)
    except InterruptedError:
        return {"status": "cancelled"}
    return {"status": "completed", "output": {"project_path": str(target / source.name)}}
