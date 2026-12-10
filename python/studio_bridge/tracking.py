"""Own the loopback MLflow viewer for one desktop connection."""

from dataclasses import asdict
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from core.project import ProjectManager
from core.training_journal import analysis_history
from webapp.storage import read_json
from webapp import ROOT


def history(project):
    tracks, archives, issues = analysis_history(project)
    rows = []
    for run in tracks[-100:][::-1]:
        record = asdict(run)
        location = archives.get((run.config_snapshot.get("job_id"), run.run_id))
        csv = Path(run.checkpoint_path).parent / "best_result.csv" if run.checkpoint_path else None
        rows.append({**record, "journal_path": str(location) if location else None,
                     "best_csv": str(csv) if csv and csv.is_file() else None})
    return {"runs": rows, "issues": issues}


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
