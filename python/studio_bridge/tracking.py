"""Project-local training comparisons and loopback MLflow viewer."""

from dataclasses import asdict
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from core.best_metrics import best_epoch_metrics, metric_label, selection_value_for_display
from core.metrics import TASK_METRIC_NAMES
from core.project import ProjectManager
from core.run_analysis import (
    best_results, epoch_series, evaluation_scope, export_epoch_csv,
    history_summary, recorded_series, result_label, run_settings, value_text,
)
from core.training_journal import analysis_history, recent_messages
from core.training_progress import run_model_name
from webapp.storage import read_json
from webapp import ROOT


HISTORY_LIMIT = 100
COMPARISON_LIMIT = 6


def _key(run):
    return run.config_snapshot.get("job_id") or "", run.run_id


def _run_files(run, archives):
    folder = archives.get((run.config_snapshot.get("job_id"), run.run_id))
    csv = Path(run.checkpoint_path).parent / "best_result.csv" if run.checkpoint_path else None
    return {"journal_path": str(folder) if folder else None,
            "best_csv": str(csv) if csv and csv.is_file() else None}


def history(project):
    tracks, archives, issues = analysis_history(project)
    rows = [{**asdict(run), "job_id": _key(run)[0], "model_name": run_model_name(run),
             **_run_files(run, archives)} for run in reversed(tracks[-HISTORY_LIMIT:])]
    return {"runs": rows, "issues": issues}


def _finite(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _seconds(run):
    # Some built-in workers create the run record *after* training, so subtracting
    # started_at from finished_at can report a misleading near-zero duration.
    total = _finite(run.config_snapshot.get("best_selection", {}).get("total_seconds"))
    if total is not None and total >= 0:
        return total
    history = run.metrics_history or {}
    elapsed = history.get("elapsed_time_sec") or []
    if (elapsed and len(elapsed) == len(history.get("epoch", elapsed))
            and _finite(elapsed[-1]) is not None and elapsed[-1] >= 0):
        return elapsed[-1]
    times = history.get("epoch_time_sec") or []
    if (times and len(times) == len(history.get("epoch", times))
            and all(_finite(value) is not None and value >= 0 for value in times)):
        return _finite(sum(times))
    return None


def _direction(name):
    metric = name.rsplit("/", 1)[-1].lower()
    if ("loss" in metric or "error" in metric or metric in ("fp", "fn", "detection_fp", "detection_fn")
            or metric.endswith(("_sec", "_seconds", "_ms"))):
        return "min"
    return "max"


def history_overview(project, offset=0):
    """List recent runs without copying entire epoch series, logs or training snapshots."""
    tracks, _, issues = analysis_history(project)
    if type(offset) is not int or offset < 0:
        raise ValueError("이력 시작 위치 오류")
    stop = max(0, len(tracks) - offset)
    rows, labels = [], {}
    for run in reversed(tracks[max(0, stop - HISTORY_LIMIT):stop]):
        metrics = best_epoch_metrics(run, project.task)
        labels.update({key: metric_label(key, project.task) for key in metrics})
        best = metrics.get(run.best_metric_name)
        if (run.best_epoch > 0 and run.best_metric_name not in ("", "unavailable")
                and run.best_metric_name not in metrics):
            best = _finite(selection_value_for_display(run, project.task))
        model = run_model_name(run)
        if model == "모델 미기록":
            model = run.config_snapshot.get("model_id") or model
        rows.append({
            "run_id": run.run_id, "job_id": _key(run)[0], "model_name": model,
            "started_at": run.started_at, "status": run.status, "best_epoch": run.best_epoch,
            "best_metric_name": run.best_metric_name, "best_metric": best, "metrics": metrics,
            "seconds": _seconds(run), "scope": evaluation_scope(run, project.task),
            # No split fingerprint in legacy runs. A folder name or project digest
            # does not establish that the same images and labels were evaluated.
            "dataset_key": (run.config_snapshot.get("experiment") or {}).get("validation_key"),
        })
    return {"runs": rows, "metric_labels": labels, "directions": {key: _direction(key) for key in labels},
            "primary_metric": TASK_METRIC_NAMES.get(project.task, {}).get("primary", ""),
            "offset": offset, "total": len(tracks), "issues": issues}


def history_analysis(project, selected):
    if not isinstance(selected, list) or not 1 <= len(selected) <= COMPARISON_LIMIT:
        raise ValueError(f"비교할 학습 기록을 1개에서 {COMPARISON_LIMIT}개까지 선택하세요.")
    tracks, archives, issues = analysis_history(project)
    by_key = {_key(run): run for run in tracks}
    runs = []
    for row in selected:
        if (not isinstance(row, dict) or set(row) != {"job_id", "run_id"}
                or not all(isinstance(value, str) for value in row.values())):
            raise ValueError("실행 ID 형식이 올바르지 않습니다.")
        run = by_key.get((row["job_id"], row["run_id"]))
        if run is None or run in runs:
            raise ValueError("이 프로젝트에 있는 서로 다른 실행을 선택하세요.")
        runs.append(run)

    comparison, scores, settings, labels = [], [], [], {}
    for run in runs:
        directory = archives.get((run.config_snapshot.get("job_id"), run.run_id))
        try:
            series = recorded_series(run, directory)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            series = epoch_series(run)
            issues.append(f"{run.run_id} 클래스별 기록 읽기 오류: {exc}")
        try:
            messages = recent_messages(directory) if directory is not None else "이 실행의 원문 로그가 없습니다."
        except (OSError, ValueError, KeyError, TypeError) as exc:
            messages = f"로그를 읽을 수 없습니다. {exc}"
        labels.update({metric: metric_label(metric, project.task) for metric in series})
        comparison.append({"run_id": run.run_id, "job_id": _key(run)[0],
                           "config_snapshot": run.config_snapshot, "checkpoint_path": run.checkpoint_path, **_run_files(run, archives),
                           "summary": history_summary(run, series), "scope": evaluation_scope(run, project.task),
                           "series": {metric: sorted(points.items()) for metric, points in series.items()},
                           "best_epoch": run.best_epoch, "messages": messages})
        scores.append(best_results(run, project.task))
        settings.append(run_settings(run))

    score_rows = []
    for key in sorted(set().union(*(value.keys() for value in scores))):
        values = [value.get(key) for value in scores]
        numbers = list(map(_finite, values))
        baseline = numbers[0]
        deltas = [_finite(value - baseline) if baseline is not None and value is not None else None
                  for value in numbers]
        score_rows.append({"label": result_label(key, project.task), "class_name": key[0], "metric": key[1],
                           "values": list(map(value_text, values)), "numbers": numbers, "deltas": deltas,
                           "delta": value_text(deltas[1] if len(deltas) > 1 else None)})
    setting_rows = []
    for key in sorted(set().union(*(value.keys() for value in settings))):
        same = len(settings) > 1 and all(key in value and value[key] == settings[0].get(key) for value in settings)
        setting_rows.append({"label": key, "same": same,
                             "values": [value_text(value[key]) if key in value else "미기록" for value in settings],
                             "recorded": [key in value for value in settings]})
    return {"comparison": comparison, "score_rows": score_rows, "setting_rows": setting_rows,
            "metric_labels": labels, "directions": {key: _direction(key) for key in labels}, "issues": issues}


def save_history_csv(project, path):
    tracks, archives, _ = analysis_history(project)
    export_epoch_csv(path, list(reversed(tracks)), archives)
    return {"path": path, "runs": len(tracks)}


class TrackingViewer:
    def __init__(self):
        self.process = None
        self.directory = None
        self.project_path = ""

    def start(self, project):
        path = ProjectManager.get_active_filepath(project)
        if path == self.project_path and self.process is not None and self.process.poll() is None:
            return self.status()
        self.close()
        self.directory = TemporaryDirectory(prefix="studio-wpf-mlflow-")
        status = Path(self.directory.name) / "viewer.json"
        self.project_path = path
        try:
            self.process = subprocess.Popen([sys.executable, str(ROOT / "gui" / "main.py"), "--mlflow-ui", path, str(status)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env={**os.environ, "PYTHONUTF8": "1"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return self.status()
        except OSError:
            self.close()
            raise

    def status(self):
        if self.directory is None or self.process is None:
            return {"status": "stopped"}
        path = Path(self.directory.name) / "viewer.json"
        if path.is_file():
            state = read_json(path)
            if "url" in state:
                url = urlsplit(state["url"])
                if url.scheme != "http" or url.hostname != "127.0.0.1" or url.port is None or url.username:
                    raise ValueError("MLflow 로컬 주소가 올바르지 않습니다.")
                if self.process.poll() is None:
                    return {"status": "ready", **state}
            elif "error" in state:
                return {"status": "failed", **state}
        if self.process.poll() is not None:
            return {"status": "failed", "error": f"MLflow 실행 종료 코드 {self.process.returncode}"}
        return {"status": "starting"}

    def close(self):
        child, self.process = self.process, None
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None
        self.project_path = ""
