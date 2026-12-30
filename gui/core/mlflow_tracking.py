"""Mirror the durable project journal into a local MLflow experiment."""
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

from filelock import FileLock

from core.project import RunRecord
from core.run_analysis import best_results, epoch_series, run_settings
from core.training_progress import run_model_name
from core.training_journal import journal_root
from webapp.storage import read_json


TERMINAL_STATES = {"completed": "FINISHED", "failed": "FAILED", "cancelled": "KILLED", "stopped": "KILLED"}


def database_path(project_file):
    return journal_root(project_file).resolve() / "mlflow.db"


def tracking_uri(project_file):
    from sqlalchemy.engine import URL
    return str(URL.create("sqlite", database=database_path(project_file).as_posix()))


def _time(value):
    return int(datetime.fromisoformat(value).timestamp() * 1000)


def _key(name):
    # MLflow's Windows store rejects e.g. AP@50. Keep such keys distinct.
    clean = re.sub(r"[^\w. /-]", "_", name)
    unique_path = all(part not in {"", ".", ".."} for part in name.split("/")) and not name.startswith("..")
    if clean == name and len(name) <= 240 and unique_path:
        return name
    clean = "/".join(p for p in clean.split("/") if p not in {"", ".", ".."}).lstrip(".")
    return clean[:220] + "_" + sha256(name.encode()).hexdigest()[:12]


def _metric_points(event):
    args = event["args"]
    kind = event["event"]
    if kind == "epoch_finished":
        epoch, train, val, scores = args
        values = {**scores, "train_loss": train, "val_loss": val}
    elif kind == "validation_classes":
        epoch, rows = args
        values = {f"class/{r['name']}/{key}": value for r in rows if r.get("name")
                  for key, value in r.items() if key != "name"}
    elif kind == "lr_updated":
        epoch, lr = args
        values = {"learning_rate": lr}
    elif kind == "best_epoch_updated":
        epoch = args[0]
        values = {"best_epoch": epoch}
    else:
        return []
    from mlflow.entities import Metric
    return [Metric(_key(key), value, _time(event["time"]), epoch) for key, value in values.items()
            if type(value) in (int, float) and math.isfinite(value)]


class ProjectTracking:
    def __init__(self, project_file):
        # MLflow reads these flags during its first import in the job/UI process.
        os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "true"
        from mlflow.tracking.client import MlflowClient

        db = database_path(project_file)
        db.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(db.with_suffix(".lock")), timeout=15)
        # Both the viewer and a training process may open a new project at once.
        with self.lock:
            uri = tracking_uri(project_file)
            self.client = MlflowClient(tracking_uri=uri, registry_uri=uri)
            experiment = self.client.get_experiment_by_name("DeepStudio")
            self.experiment_id = experiment.experiment_id if experiment else self.client.create_experiment(
                "DeepStudio", artifact_location=(db.parent / "artifacts").as_uri())

    def _params(self, run_id, values):
        from mlflow.entities import Param
        params = [Param(_key(k), v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
                  for k, v in values.items()]
        for start in range(0, len(params), 100):
            self.client.log_batch(run_id, params=params[start:start + 100], synchronous=True)

    def _metrics(self, run_id, points):
        for start in range(0, len(points), 500):
            self.client.log_batch(run_id, metrics=points[start:start + 500], synchronous=True)

    def _result(self, run_id, record, task, timestamp, prefix=""):
        from mlflow.entities import Metric
        if record.best_epoch < 1:
            return
        values = {}
        for (name, key), value in best_results(record, task).items():
            if value is not None:
                label = f"class/{name}/{key}" if name else key
                values[prefix + "best/" + label] = value
        self._metrics(run_id, [Metric(_key(key), value, timestamp, record.best_epoch) for key, value in values.items()])

    def _find(self, key, token):
        from mlflow.entities import ViewType
        rows = self.client.search_runs([self.experiment_id], f"tags.`{key}` = '{token}'",
                                       run_view_type=ViewType.ALL, max_results=1)
        return rows[0] if rows else None

    def import_saved(self, record, task):
        """Import a pre-journal project run once, at its recorded epoch coordinates."""
        from mlflow.entities import Metric
        token = sha256(json.dumps([record.config_snapshot.get("job_id"), record.run_id, record.started_at],
                                   ensure_ascii=False).encode()).hexdigest()
        with self.lock:
            run = self._find("studio.legacy", token)
            if run and (run.info.lifecycle_stage == "deleted" or run.data.tags.get("studio.imported") == "true"):
                return
            if run is None:
                run = self.client.create_run(self.experiment_id, run_name=record.run_id,
                    start_time=_time(record.started_at) if record.started_at else None,
                    tags={"studio.legacy": token, "studio.run_id": record.run_id, "studio.task": task,
                          "studio.model": run_model_name(record), "studio.status": record.status,
                          "studio.source": "dvproj", "studio.metric_time": "run timestamp; use epoch step"})
            run_id = run.info.run_id
            timestamp = _time(record.finished_at) if record.finished_at else run.info.start_time
            self._params(run_id, run_settings(record))
            for key, epochs in epoch_series(record).items():
                self._metrics(run_id, [Metric(_key(key), value, timestamp, epoch) for epoch, value in epochs.items()
                                       if value is not None])
            self._result(run_id, record, task, timestamp)
            if record.best_epoch > 0:
                self._metrics(run_id, [Metric("best_epoch", record.best_epoch, timestamp, record.best_epoch)])
            if record.status in TERMINAL_STATES:
                self.client.set_terminated(run_id, TERMINAL_STATES[record.status], end_time=timestamp)
            self.client.set_tag(run_id, "studio.imported", "true")

    def sync(self, directory):
        """The stored byte offset and metric timestamps make reopening/retry idempotent."""
        from mlflow.entities import RunTag

        directory = Path(directory)
        if not re.fullmatch(r"[0-9a-f]{32}", directory.name):
            raise ValueError("학습 기록 폴더의 실행 식별자를 읽을 수 없습니다")
        with self.lock:
            meta = read_json(directory / "run.json")
            if meta.get("version") != 1:
                raise ValueError("지원하지 않는 학습 기록 형식")
            run = self._find("studio.archive", directory.name)
            if run and run.info.lifecycle_stage == "deleted":
                return run.info.run_id
            config = meta["config"]
            if run is None:
                model = config["model"].get("model_id") or run_model_name(RunRecord(config_snapshot=config))
                run = self.client.create_run(self.experiment_id, start_time=_time(meta["started_at"]),
                    run_name=f"{model} · {meta['started_at'][11:19]}", tags={
                        "studio.archive": directory.name, "studio.job": meta["job_id"], "studio.model": model,
                        "studio.task": config["task"], "studio.version": meta["studio_version"]})
            run_id = run.info.run_id
            tags = run.data.tags
            if meta.get("ended_at") and tags.get("studio.ended_at") == meta["ended_at"] and run.info.status != "RUNNING":
                return run_id
            requested = run_settings(RunRecord(config_snapshot=config))
            if "studio.offset" not in tags:
                self._params(run_id, requested)

            offset = int(tags.get("studio.offset", 0))
            path = directory / "events.jsonl"
            if path.is_file():
                with path.open("rb") as stream:
                    stream.seek(offset)
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        self._metrics(run_id, _metric_points(json.loads(line)))
                        offset = stream.tell()
            batch_tags = [RunTag("studio.offset", str(offset)), RunTag("studio.status", meta["status"])]
            experiment = meta.get("experiment") or {}
            for key in ("dataset_key", "seed", "group", "action"):
                if experiment.get(key) is not None:
                    batch_tags.append(RunTag("studio." + key, str(experiment[key])))
            if meta.get("ended_at"):
                result_file = directory / "results.json"
                records = [RunRecord(**r) for r in read_json(result_file)] if result_file.is_file() else []
                for record in records:
                    prefix = "" if len(records) == 1 else record.run_id + "/"
                    self._result(run_id, record, config["task"], _time(meta["ended_at"]), prefix)
                    changed = {prefix + "result." + k: v for k, v in run_settings(record).items()
                               if k not in requested or v != requested[k]}
                    self._params(run_id, changed)
                batch_tags.extend([RunTag("studio.ended_at", meta["ended_at"]),
                                   RunTag("studio.run_ids", json.dumps(meta.get("run_ids", []), ensure_ascii=False))])
                if meta.get("error"):
                    batch_tags.append(RunTag("studio.error", meta["error"][:5000]))
            self.client.log_batch(run_id, tags=batch_tags, synchronous=True)
            if meta.get("ended_at"):
                status = TERMINAL_STATES.get(meta["status"], "FAILED")
                self.client.set_terminated(run_id, status, end_time=_time(meta["ended_at"]))
            return run_id
