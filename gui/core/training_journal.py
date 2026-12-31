"""Durable project-local events for the built-in training worker and analysis UI."""
from collections import deque
from dataclasses import fields
from datetime import datetime
import json
import os
import shutil
from pathlib import Path
from numbers import Real
from threading import Lock
from uuid import uuid4

from core.project import ProjectManager, RunRecord
from core.version import APP_VERSION
from webapp.storage import json_value, read_json, write_json


def now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def journal_root(project_file):
    path = Path(project_file)
    return path.parent / "training_logs" / path.name


class TrainingJournal:
    def __init__(self, project, job_id):
        self.directory = journal_root(project["filepath"]) / uuid4().hex
        self.directory.mkdir(parents=True, exist_ok=False)
        self._lock = Lock()
        self.header = {
            "version": 1, "studio_version": APP_VERSION, "job_id": job_id, "started_at": now(), "status": "unclosed",
            "config": {k: project.get(k, {}) for k in ("task", "data", "training", "model")},
        }
        write_json(self.directory / "run.json", self.header)

    def event(self, name, args):
        if name not in {"log_message", "training_error", "epoch_finished", "lr_updated", "best_epoch_updated",
                        "early_stopped", "training_finished", "validation_classes", "layer_debug"}:
            return
        entry = {"time": now(), "event": name, "args": json_value(args)}
        with self._lock, (self.directory / "events.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            if name in {"epoch_finished", "best_epoch_updated", "training_error"}:
                stream.flush()
                os.fsync(stream.fileno())

    def finish(self, result, job_dir):
        runs = result.get("output", {}).get("runs", []) if isinstance(result.get("output"), dict) else []
        if not runs and (job_dir / "project_result.json").is_file():
            # The worker can finish training but fail to update a changed project.
            saved = read_json(job_dir / "project_result.json")
            runs = [r for r in saved.get("runs", []) if r.get("config_snapshot", {}).get("job_id") == self.header["job_id"]]
        if runs:
            write_json(self.directory / "results.json", runs)
        console = job_dir / "console.log"
        if console.is_file() and not console.is_symlink():
            try:
                shutil.copyfile(console, self.directory / "console.log")
            except OSError as exc:
                self.header["console_error"] = str(exc)
        self.header.update(status=result["status"], ended_at=now(), error=result.get("error", ""),
                           run_ids=[r["run_id"] for r in runs])
        write_json(self.directory / "run.json", self.header)


def _events(directory):
    path = directory / "events.jsonl"
    if path.is_file():
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # A live writer or interrupted process may leave a partial final line.
                item = json.loads(line)
                if not isinstance(item, dict) or not isinstance(item.get("args"), list) or "event" not in item:
                    raise ValueError("이벤트 형식을 읽을 수 없습니다")
                yield item


def recorded_classes(directory, epochs):
    columns = {}
    for event in _events(directory):
        if event["event"] != "validation_classes":
            continue
        epoch, classes = event["args"]
        if epoch not in epochs:
            continue
        for row in classes:
            if not row.get("name"):
                continue
            for metric, value in row.items():
                if metric in {"iou", "dice", "ap_50", "ap_50_95", "precision", "recall", "predicted_pixels", "support"}:
                    if isinstance(value, Real) and not isinstance(value, bool):
                        columns.setdefault(f"class/{row['name']}/{metric}", {})[epoch] = value
    return columns


def recent_messages(directory, limit=200):
    header = read_json(directory / "run.json")
    lines = deque(maxlen=limit)
    for event in _events(directory):
        if event["event"] in ("log_message", "training_error") and event["args"]:
            lines.append(f"{event['time']}  {event['args'][0]}")
    for key in ("error", "journal_error"):
        if header.get(key):
            lines.append(str(header[key]))
    return "\n".join(lines)


def _partial_run(directory, header):
    run = RunRecord(run_id=directory.name[:12], started_at=header["started_at"],
                    finished_at=header.get("ended_at", ""), status=header["status"],
                    best_metric=None, best_metric_name="unavailable", config_snapshot=dict(header["config"]))
    run.config_snapshot["job_id"] = header["job_id"]
    observations = {}
    class_evaluations = {}
    for event in _events(directory):
        args = event["args"]
        if event["event"] == "epoch_finished":
            epoch, train, val, metrics = args
            observations.setdefault(epoch, {}).update({**metrics, "train_loss": train, "val_loss": val})
        elif event["event"] == "lr_updated":
            observations.setdefault(args[0], {})["learning_rate"] = args[1]
        elif event["event"] == "validation_classes":
            class_evaluations[args[0]] = args[1]
        elif event["event"] == "best_epoch_updated":
            run.best_epoch = args[0]
    epochs = sorted(e for e, row in observations.items() if "train_loss" in row)
    if run.best_epoch in class_evaluations:
        run.eval_results = {"task": header["config"]["task"], "per_class": class_evaluations[run.best_epoch]}
    run.epochs_done = len(epochs)
    run.metrics_history = {"epoch": epochs}
    for key in sorted({k for e in epochs for k in observations[e]}):
        run.metrics_history[key] = [observations[e].get(key) for e in epochs]
    return run


def analysis_history(project):
    """Read the archive for display only. Never write recovered runs into the project."""
    records = list(project.runs)
    archived = {}
    issues = []
    known = {(r.config_snapshot.get("job_id"), r.run_id): r for r in records}
    root = journal_root(ProjectManager.get_active_filepath(project))
    for meta in sorted(root.glob("*/run.json")):
        try:
            header = read_json(meta)
            if not isinstance(header, dict) or header.get("version") != 1:
                raise ValueError("지원하지 않는 학습 로그 형식")
            directory = meta.parent
            job_id = header["job_id"]
            sources = [(job_id, rid) for rid in header.get("run_ids", [])]
            if sources and all(key in known for key in sources):
                for key in sources:
                    archived[key] = directory
                continue
            saved = directory / "results.json"
            if saved.is_file():
                stored = read_json(saved)
                if not isinstance(stored, list) or not stored or any(not isinstance(row, dict) or
                        not row.get("run_id") for row in stored):
                    raise ValueError("저장된 학습 결과 형식을 읽을 수 없습니다")
                allowed = {f.name for f in fields(RunRecord)}
                runs = [RunRecord(**{k: v for k, v in row.items() if k in allowed}) for row in stored]
            else:
                runs = [_partial_run(directory, header)]
            for run in runs:
                key = (job_id, run.run_id)
                if key in known:
                    run = known[key]
                else:
                    if header["status"] == "failed":
                        run.status = "failed"
                    records.append(run)
                    known[key] = run
                archived[key] = directory
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(f"{meta.parent.name}: {exc}")
    # Keep the project order for legacy runs without timestamps and for ties.
    if archived:
        records.sort(key=lambda r: r.started_at or "")
    return records, archived, issues
