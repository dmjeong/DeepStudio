"""Local MLflow Tracking UI, launched in its own process by the desktop app."""
import os
import sys

from core.project import ProjectManager
from webapp.storage import read_json, write_json
from core.mlflow_tracking import ProjectTracking, database_path, tracking_uri


def load_history(project_file, warning=print):
    root = database_path(project_file).parent
    tracking = ProjectTracking(project_file)
    jobs = set()
    archived_ids = set()
    for meta in sorted(root.glob("*/run.json")):
        try:
            tracking.sync(meta.parent)
            header = read_json(meta)
            jobs.add(header["job_id"])
            archived_ids.update(header.get("run_ids", []))
        except Exception as exc:
            # One unreadable archive must not hide the other experiments.
            warning(f"{meta.parent.name}: {exc}")

    project = ProjectManager.load(project_file)
    for record in project.runs:
        if record.config_snapshot.get("job_id") in jobs or record.run_id in archived_ids:
            continue
        try:
            tracking.import_saved(record, project.task)
        except Exception as exc:
            warning(f"{record.run_id}: {exc}")
    return tracking


def serve(project_file, status_path=None):
    # The skinny distribution also provides the mlflow namespace, but lacks the full UI.
    from importlib.metadata import PackageNotFoundError, version
    try:
        version("mlflow")
    except PackageNotFoundError:
        raise ModuleNotFoundError("MLflow 전체 패키지가 이 실행 환경에 설치되어 있지 않습니다.", name="mlflow") from None
    root = database_path(project_file).parent
    issues = []
    tracking = load_history(project_file, issues.append)
    import uvicorn  # MLflow checks for a server host when its Flask routes are imported.
    from mlflow.server.constants import ARTIFACT_ROOT_ENV_VAR, BACKEND_STORE_URI_ENV_VAR
    os.environ[BACKEND_STORE_URI_ENV_VAR] = tracking_uri(project_file)
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri(project_file)
    os.environ[ARTIFACT_ROOT_ENV_VAR] = (root / "artifacts").as_uri()
    os.environ["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] = "false"

    class Viewer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started:
                port = self.servers[0].sockets[0].getsockname()[1]
                url = f"http://127.0.0.1:{port}/#/experiments/{tracking.experiment_id}/runs?workflowType=machine_learning"
                if status_path:
                    write_json(status_path, {"url": url, "issues": issues})
                else:
                    for issue in issues:
                        print(issue, file=sys.stderr)
                    print(f"MLFLOW_READY {url}", flush=True)

    from mlflow.server.fastapi_app import app
    config = uvicorn.Config(app, host="127.0.0.1", port=0,
                            access_log=False, loop="asyncio", http="h11", ws="none")
    Viewer(config).run()


if __name__ == "__main__":
    serve(sys.argv[1])
