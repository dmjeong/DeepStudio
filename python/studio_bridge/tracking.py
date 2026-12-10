"""Own the loopback MLflow viewer for one desktop connection."""

from dataclasses import asdict
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from core.best_metrics import metric_label
from core.project import ProjectManager
from core.run_analysis import (
    best_results, epoch_series, evaluation_scope, export_epoch_csv,
    history_summary, recorded_series, result_label, run_settings, value_text,
)
from core.training_journal import analysis_history, recent_messages
from core.training_progress import run_model_name
from webapp.storage import read_json
from webapp import ROOT


def _key(run):
    return run.config_snapshot.get("job_id") or "", run.run_id


def history(project):
    tracks, archives, issues = analysis_history(project)
    rows = []
    for run in tracks[-100:][::-1]:
        record = asdict(run)
        location = archives.get((run.config_snapshot.get("job_id"), run.run_id))
        csv = Path(run.checkpoint_path).parent / "best_result.csv" if run.checkpoint_path else None
        rows.append({**record, "job_id": _key(run)[0], "model_name": run_model_name(run),
                     "journal_path": str(location) if location else None,
                     "best_csv": str(csv) if csv and csv.is_file() else None})
    return {"runs": rows, "issues": issues}


def history_analysis(project, selected):
    if not isinstance(selected, list) or not 1 <= len(selected) <= 2:
        raise ValueError("비교할 실행을 한 개 또는 두 개 선택하세요.")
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
        comparison.append({"summary": history_summary(run, series), "scope": evaluation_scope(run, project.task),
                           "series": {metric: sorted(points.items()) for metric, points in series.items()},
                           "best_epoch": run.best_epoch, "messages": messages})
        scores.append(best_results(run, project.task))
        settings.append(run_settings(run))

    score_rows = []
    for key in sorted(set().union(*(value.keys() for value in scores))):
        values = [value.get(key) for value in scores]
        delta = values[1] - values[0] if len(values) == 2 and all(type(value) in (int, float) for value in values) else None
        score_rows.append({"label": result_label(key, project.task), "values": list(map(value_text, values)),
                           "delta": value_text(delta)})
    setting_rows = []
    for key in sorted(set().union(*(value.keys() for value in settings))):
        same = len(settings) == 2 and all(key in value for value in settings) and settings[0][key] == settings[1][key]
        setting_rows.append({"label": key, "same": same,
                             "values": [value_text(value[key]) if key in value else "미기록" for value in settings]})
    return {"comparison": comparison, "score_rows": score_rows, "setting_rows": setting_rows,
            "metric_labels": labels, "issues": issues}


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
