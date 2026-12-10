"""Compare saved and archived runs through the WPF protocol."""

from dataclasses import asdict
import csv
import json

from core.project import ProjectManager, RunRecord
from core.training_journal import TrainingJournal
from model_runtime.worker_protocol import request_frame
from studio_bridge.bridge import StudioBridge
from webapp.storage import project_view


def test_wpf_compare_real_epoch_coordinates_and_export_archive(tmp_path):
    project = ProjectManager.create_new("학습 비교", "segment", str(tmp_path / "project"), ["background", "크랙"])
    ProjectManager.save(project)
    view = project_view(project)
    first = RunRecord(run_id="saved-a", status="completed", best_epoch=4, best_metric_name="mIoU", best_metric=.5,
                      metrics_history={"epoch": [2, 4, 7], "val_loss": [.8, None, .6]},
                      eval_results={"per_class": [{"name": "크랙", "iou": .5}]},
                      config_snapshot={"task": "segment", "model_id": "unet_lite", "job_id": "job-a",
                                       "training": {"batch_size": 2, "epochs": 3}})
    second = RunRecord(run_id="saved-b", status="completed", best_epoch=7, best_metric_name="mIoU", best_metric=.75,
                       metrics_history={"epoch": [7, 9], "val_loss": [.4, .5]},
                       eval_results={"per_class": [{"name": "크랙", "iou": .75}]},
                       config_snapshot={"task": "segment", "model_id": "unet_lite", "job_id": "job-b",
                                        "training": {"batch_size": 4, "epochs": 3}})
    project.runs.append(first)
    path = ProjectManager.save(project)
    journal = TrainingJournal(view, "job-b")
    journal.event("log_message", ["한글 원문 로그"])
    journal.event("validation_classes", [7, [{"name": "크랙", "iou": .75}]])
    journal.finish({"status": "completed", "output": {"runs": [asdict(second)]}}, tmp_path)
    bridge = StudioBridge(tmp_path / "bridge")

    def request(command, **payload):
        response = bridge.dispatch(request_frame(command, command, payload=json.dumps(payload).encode("utf-8")))
        return response, json.loads(response.payload) if response.payload else None

    try:
        _, history = request("training_history", project_path=path)
        assert {row["run_id"] for row in history["runs"]} == {"saved-a", "saved-b"}
        assert next(row for row in history["runs"] if row["run_id"] == "saved-b")["journal_path"] == str(journal.directory)
        selected = [{"job_id": "job-a", "run_id": "saved-a"}, {"job_id": "job-b", "run_id": "saved-b"}]
        _, compare = request("training_history", project_path=path, selected=selected)
        a, b = compare["comparison"]
        assert a["series"]["val_loss"] == [[2, .8], [4, None], [7, .6]]
        assert b["series"]["class/크랙/iou"] == [[7, .75]]
        assert "한글 원문 로그" in b["messages"]
        assert any(row["label"].startswith("크랙 /") and row["delta"] == "0.25" for row in compare["score_rows"])
        settings = {row["label"]: row for row in compare["setting_rows"]}
        assert settings["training.batch_size"]["values"] == ["2", "4"] and not settings["training.batch_size"]["same"]
        assert settings["training.epochs"]["same"]

        output = tmp_path / "전체 에폭.csv"
        _, exported = request("training_history_csv", project_path=path, path=str(output))
        assert exported["runs"] == 2
        with output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert set((row["run_id"], row["epoch"]) for row in rows) == {
            ("saved-a", "2"), ("saved-a", "4"), ("saved-a", "7"), ("saved-b", "7"), ("saved-b", "9"),
        }
        assert next(row for row in rows if row["run_id"] == "saved-b")["metric.class/크랙/iou"] == "0.75"
        refused, _ = request("training_history", project_path=path, selected=[selected[0], selected[0]])
        assert refused.header["status"] == "error"
    finally:
        bridge.close()
