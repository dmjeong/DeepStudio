"""Compare saved and archived runs through the WPF protocol."""

from dataclasses import asdict
import csv
import json

import pytest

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
        _, overview = request("training_history", project_path=path, overview=True)
        assert overview["total"] == 2
        assert {row["run_id"]: row["metrics"]["val_loss"] for row in overview["runs"]} == {
            "saved-a": None, "saved-b": .4,
        }
        selected = [{"job_id": "job-a", "run_id": "saved-a"}, {"job_id": "job-b", "run_id": "saved-b"}]
        _, compare = request("training_history", project_path=path, selected=selected)
        a, b = compare["comparison"]
        assert [a["job_id"], b["job_id"]] == ["job-a", "job-b"]
        assert a["run_id"] == "saved-a" and b["run_id"] == "saved-b"
        assert a["journal_path"] is None and b["journal_path"] == str(journal.directory)
        assert b["config_snapshot"]["training"]["batch_size"] == 4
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


def test_model_analysis_across_architectures_preserves_best_gaps_and_reference_order(tmp_path):
    project = ProjectManager.create_new("모델별 분석", "segment", str(tmp_path / "project"), ["background", "크랙"])
    for index, (model, best) in enumerate((("unet_lite", .5), ("unet_resnet18", .75), ("dinov2_vits14_seg", .625))):
        # The same run id can exist under different job ids in archived runs.
        config = {"engine": "builtin", "model_id": model, "job_id": f"job-{index}",
                  "training": {"batch_size": 2 if index < 2 else 4, "epochs": 2},
                  "data": {"val_dir": "val", "class_names": ["background", "크랙"]}}
        if index == 0:
            config["best_selection"] = {"epoch": 2, "total_seconds": 15.0, "metrics": {"dice_score": .825}}
        times = ({"elapsed_time_sec": [2., 10.]}, {"epoch_time_sec": [3., 4.]}, {"epoch_time_sec": [1., None]})
        project.runs.append(RunRecord(
            run_id="shared", status="completed", best_epoch=2, best_metric_name="mIoU", best_metric=best,
            config_snapshot=config, metrics_history={"epoch": [2, 4], "val_loss": [0. if index == 0 else .25, 10.],
                                                     "mIoU": [best, .125], **times[index]},
            eval_results={"per_class": [{"name": "크랙", "iou": best, "fn": index}]}))
    project.runs.append(RunRecord(run_id="failed", status="failed", best_metric_name="mIoU",
                                  config_snapshot={"model_id": "unet_lite"}))
    path = ProjectManager.save(project)
    bridge = StudioBridge(tmp_path / "bridge")

    def read(**params):
        payload = json.dumps({"project_path": path, **params}).encode()
        return bridge.dispatch(request_frame("training_history", "training_history", payload=payload))

    try:
        summary = json.loads(read(overview=True).payload)
        assert summary["total"] == 4 and summary["primary_metric"] == "mIoU"
        assert summary["directions"]["val_loss"] == "min" and summary["directions"]["mIoU"] == "max"
        assert summary["metric_labels"]["dice_score"] == "Dice Score"
        failed, c, b, a = summary["runs"]
        assert [x["model_name"] for x in (a, b, c)] == ["unet_lite", "unet_resnet18", "dinov2_vits14_seg"]
        assert failed["best_metric"] is None and not failed["metrics"] and failed["status"] == "failed"
        assert a["metrics"]["val_loss"] == 0. and a["metrics"]["dice_score"] == .825
        assert [x["seconds"] for x in (a, b, c, failed)] == [15., 7., None, None]
        assert "크랙" in a["scope"] and all(x["dataset_key"] is None for x in summary["runs"])
        assert not any("config_snapshot" in x or "metrics_history" in x for x in summary["runs"])
        ids = [{"run_id": x["run_id"], "job_id": x["job_id"]} for x in (c, b, a, failed)]
        detail = json.loads(read(selected=ids).payload)
        scores = {(row["class_name"], row["metric"]): row for row in detail["score_rows"]}
        assert scores["크랙", "iou"]["numbers"] == [.625, .75, .5, None]
        assert scores["크랙", "iou"]["deltas"] == [0., .125, -.125, None]
        assert scores["", "dice_score"]["deltas"] == [None] * 4
        assert [row["job_id"] for row in detail["comparison"]] == [row["job_id"] for row in ids]
        assert next(row for row in detail["setting_rows"] if row["label"] == "training.batch_size")["recorded"] == [True, True, True, False]
        assert len(detail["comparison"]) == 4 and not detail["comparison"][-1]["series"]
        three = json.loads(read(selected=ids[2::-1]).payload)
        settings = {row["label"]: row for row in three["setting_rows"]}
        assert settings["training.epochs"]["same"] and not settings["training.batch_size"]["same"]
        assert settings["training.batch_size"]["values"] == ["2", "2", "4"]
        for invalid in ([], ids + ids, [ids[0], ids[0]], [{"run_id": "missing", "job_id": ""}], [{}]):
            assert read(selected=invalid).header["status"] == "error"
    finally:
        bridge.close()


def test_model_overview_is_bounded_and_selection_accepts_six(tmp_path):
    from studio_bridge.tracking import history_analysis, history_overview

    project = ProjectManager.create_new("분류", "classify", str(tmp_path / "p"), ["ok", "ng"])
    project.runs = [RunRecord(run_id=str(n), best_metric_name="accuracy", best_epoch=1, best_metric=n / 100.,
                              config_snapshot={"engine": "builtin", "model_id": "demo"}) for n in range(101)]
    ProjectManager.save(project)
    overview = history_overview(project)
    assert overview["primary_metric"] == "accuracy"
    assert overview["total"] == 101 and len(overview["runs"]) == 100
    assert [overview["runs"][i]["run_id"] for i in (0, -1)] == ["100", "1"]
    ids = [{"job_id": "", "run_id": str(n)} for n in range(6)]
    assert len(history_analysis(project, ids)["comparison"]) == 6
    with pytest.raises(ValueError, match="6"):
        history_analysis(project, [*ids, {"job_id": "", "run_id": "6"}])


def test_model_overview_detection_and_unmeasured_anomaly(tmp_path):
    from studio_bridge.tracking import history_overview

    detection = ProjectManager.create_new("탐지", "detect", str(tmp_path / "d"), ["crack"])
    detection.runs = [
        RunRecord(run_id="legacy", status="completed", best_epoch=2, best_metric_name="metrics/mAP50-95(B)",
                  best_metric=.95, metrics_history={"epoch": [2, 3], "metrics/mAP50-95(B)": [.75, .95]}),
        RunRecord(run_id="absent", status="completed", best_epoch=2, best_metric_name="mAP_50_95",
                  best_metric=-1., metrics_history={"epoch": [2, 3], "elapsed_time_sec": [2.]}),
    ]
    ProjectManager.save(detection)
    absent, legacy = history_overview(detection)["runs"]
    assert legacy["best_metric"] == legacy["metrics"]["mAP_50_95"] == .75
    assert absent["metrics"]["mAP_50_95"] is None and absent["best_metric"] is None
    assert absent["seconds"] is None
    anomaly = ProjectManager.create_new("이상", "anomaly", str(tmp_path / "a"), ["ok", "ng"])
    anomaly.runs = [RunRecord(run_id="patch", status="completed", best_epoch=1, best_metric_name="unavailable",
                              best_metric=0., eval_results={"auroc": None})]
    ProjectManager.save(anomaly)
    patch, = history_overview(anomaly)["runs"]
    assert patch["best_metric"] is None and patch["metrics"]["auroc"] is None
