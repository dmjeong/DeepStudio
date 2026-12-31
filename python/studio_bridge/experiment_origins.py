"""Read-only lineage checks for project-owned generated images.

A source string in a generation batch is not permission to open that path.
We only compare it to project images already enumerated by the input scan.
"""
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import re
import unicodedata

from core.class_management import _plain_path
from webapp.storage import read_json


_DIFFUSION = re.compile(r"dg_(\d{6}_\d{6}_[a-f0-9]{6})_(gen_\d+)\.png", re.I)
_PROCEDURAL = re.compile(r"generated-([a-f0-9]{32})\.png", re.I)


def identity(value):
    return unicodedata.normalize("NFC", value.strip()).casefold()


def _batch(root, *components):
    # No globbing or paths taken directly from individual records.
    path = root
    for component in components:
        path = _plain_path(path / component)
    if not path.is_file():
        return {}
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"생성 기록 형식이 잘못됐습니다. {path.name}")
    return data


def _procedural_records(root):
    # In-place publications keep the batch beside publications/. A portable
    # copy may not include it. In that case request explicit parent groups.
    if root.parent.name != "publications" or root.parent.parent.name != "project_generation":
        return {}
    publication = _batch(root, "manifest.json")
    batch_id = publication.get("batch_id")
    if not isinstance(batch_id, str) or not re.fullmatch("[a-f0-9]{32}", batch_id):
        return {}
    batch = _batch(root.parent.parent, "batches", batch_id, "manifest.json")
    if batch.get("id") != batch_id:
        return {}
    approved = set(publication.get("approved", []))
    # Hash by the published pixels, not just the conventional basename.
    # A split move may also rename the generated image.
    result = {}
    for sample in batch.get("samples", []):
        if sample.get("id") in approved:
            image = sample.get("hashes", {}).get("image.png")
            parent = sample.get("source_sha256")
            if isinstance(image, str) and isinstance(parent, str) and re.fullmatch("[a-f0-9]{64}", parent):
                result.setdefault(image, set()).add(parent)
    return result


def audit_origins(project, files, absolute_paths, overlaps):
    rows = {r["split"] + "/" + r["path"]: r for r in files if r["type"] == "image"}
    # Compare the SHA of a generated sample's source to ordinary images AND
    # other generated samples, even when its original has moved to another split.
    seen, batches, gaps = {}, {}, []
    root = Path(project.project_dir)
    procedural = _procedural_records(root)
    parent_groups = Counter(identity(r["group"]["parent"]) for r in rows.values() if r.get("group", {}).get("parent"))
    for row in rows.values():
        seen.setdefault(row["sha256"], row["split"])
    for key, row in rows.items():
        explicit = row.get("group", {}).get("parent", "")
        declared = False
        sources = set(procedural.get(row["sha256"], ()))
        file = Path(row["path"]).name
        item = _DIFFUSION.fullmatch(file)
        generated = _PROCEDURAL.fullmatch(file)
        if item:
            batch_id, code = item.groups()
            if batch_id not in batches:
                data = _batch(root, "datagen_studio", "batches", batch_id, "batch.json")
                batches[batch_id] = {r["id"]: r for r in data.get("items", [])} if data.get("id") == batch_id else {}
            sample = batches[batch_id].get(code)
            if sample and sample.get("source"):
                source = os.path.normcase(os.path.normpath(sample["source"]))
                if source in absolute_paths:
                    sources.add(absolute_paths[source])
                else:
                    # Keep only an opaque identity for two variants of an
                    # external source. A moved local original needs a group.
                    row["source_path_id"] = sha256(source.encode()).hexdigest()
                    sources.add(row["source_path_id"])
            elif sample and sample.get("mode") == "similar" and "source" in sample:
                row["unconditional"] = True
        if explicit:
            # A parent may reference an existing original by split-relative
            # path instead of requiring a duplicate tag on the original row.
            parent_key = explicit.strip().replace("\\", "/")
            if parent_key in rows:
                if parent_key == key:
                    raise ValueError(f"{key}를 자기 자신의 parent로 지정할 수 없습니다.")
                sources.add(rows[parent_key]["sha256"])
                declared = True
            elif parent_key.partition("/")[0] in {"train", "val", "test"}:
                raise ValueError(f"{key}의 parent 원본 경로가 없습니다. {parent_key}")
            elif re.fullmatch("[a-fA-F0-9]{64}", parent_key):
                sources.add(parent_key.lower())
                declared = True
            else:
                declared = parent_groups[identity(explicit)] > 1
        if (item or generated) and not (declared or row.get("unconditional")) and (
                not sources or row.get("source_path_id")):
            gaps.append(key)
        if sources:
            row["source_ids"] = sorted(sources)
            for source in sources:
                if seen.setdefault(source, row["split"]) != row["split"]:
                    overlaps.add("생성 원본")
    return gaps
