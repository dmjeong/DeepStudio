"""웹 서버와 메모리를 공유하지 않는 계산 프로세스. GUI 모듈을 로드하지 않는다."""

from dataclasses import asdict
from contextlib import chdir, suppress
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
import traceback
from datetime import datetime

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

from webapp.storage import digest, json_value, read_json, restore_project, write_json
from webapp.locking import exclusive_file, parallel_cpu_job


class JobContext:
    def __init__(self, directory, monitor_parent=True, parent_pid=None, parent_started=None):
        self.directory = Path(directory)
        self.parent_closed = threading.Event()
        self.failure = ""
        self.training_journal = None
        self.mlflow = None
        self.monitor_done = threading.Event()
        if monitor_parent:
            threading.Thread(target=self._parent_process, args=(parent_pid, parent_started), daemon=True).start()

    def _parent_process(self, pid, started):
        # stdin.read 대기와 torch/cv2의 Windows 표준입력 검사를 겹치지 않는다.
        import psutil
        try:
            parent = psutil.Process(pid or os.getppid())
            while not self.monitor_done.is_set():
                if not parent.is_running() or (started is not None and parent.create_time() != started):
                    self.parent_closed.set()
                    return
                self.monitor_done.wait(.5)
        except psutil.NoSuchProcess:
            self.parent_closed.set()

    def cancelled(self):
        return self.parent_closed.is_set() or (self.directory / "cancel").exists()

    def emit(self, event, args):
        if event == "training_error":
            self.failure = str(args[0])
        journal = self.training_journal
        if journal is not None and not journal.header.get("journal_error"):
            try:
                journal.event(event, args)
            except (OSError, ValueError) as exc:
                journal.header["journal_error"] = f"프로젝트 학습 로그 저장 중단 ({journal.directory}): {exc}"
                self.emit("log_message", [journal.header["journal_error"]])
        if event == "epoch_finished":
            self.sync_mlflow()
        message = json.dumps(json_value({"event": event, "args": args}), ensure_ascii=False, allow_nan=False)
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")

    def sync_mlflow(self):
        if self.mlflow is not None and self.training_journal is not None:
            try:
                self.mlflow.sync(self.training_journal.directory)
            except Exception as exc:
                self.mlflow = None
                self.emit("log_message", [f"MLflow 기록 보류: {exc}. MLflow 화면을 열면 프로젝트 로그로 다시 시도합니다."])


def _container_model_spec(project):
    """Return a container-only catalog spec, if the project selects one."""
    model_id = getattr(project.model, "model_id", "")
    if not model_id:
        return None
    try:
        from core.model_registry import registry_with_installed_packs
        registry, _ = registry_with_installed_packs()
        spec = registry.get(model_id)
    except (ImportError, KeyError, ValueError):
        spec = None
    if spec is not None:
        return spec if "container" in spec.runtimes and "windows_native" not in spec.runtimes else None
    # Web jobs can use a state-directory model root that is different from
    # the worker process' default user-data root.  The project stores the
    # activated pack path, so inspect only its manifest as a safe fallback.
    pack_path = getattr(project.model, "pack_path", "")
    if not isinstance(pack_path, str) or not pack_path:
        return None
    try:
        pack_root = Path(pack_path).expanduser().resolve(strict=True)
        manifest_path = pack_root / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if (isinstance(manifest, dict) and manifest.get("model_id") == model_id and
            "container" in manifest.get("runtimes", ()) and
            "windows_native" not in manifest.get("runtimes", ())):
        from types import SimpleNamespace
        return SimpleNamespace(display_name=(manifest.get("family") or model_id), runtimes=("container",))
    return None


def _train_builtin_project(context, project, device, *, class_report=False):
    """Train a registered adapter with the selected weight source."""
    from core.project import ProjectManager, RunRecord
    from core.training_artifacts import publish_best, training_hyperparameters
    from train.train_builtin import train_builtin

    model_id = project.model.model_id
    if model_id == "dinomaly_vits14":
        from core.dinomaly_trainer import train_project
        return train_project(context, project, device)
    from models.builtin_models import BUILTIN_MODEL_SPECS
    spec = BUILTIN_MODEL_SPECS.get(model_id)
    if spec is None or spec.task != project.task:
        return None
    cfg, data = project.training, project.data
    original_size = bool(getattr(cfg, "original_size_training", False))
    run_id = ProjectManager.new_run_id(task=project.task, model_name=model_id,
                                       input_size=cfg.input_size,
                                       project_dir=project.project_dir,
                                       original_size=original_size)
    run_dir = Path(project.project_dir) / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    context.emit("log_message", [f"기본 모델 학습: {model_id}"])
    history = []

    def log(message):
        if isinstance(message, dict) and message.get("event") == "epoch_finished":
            history.append(dict(message))
            epoch = int(message["epoch"])
            total = int(message["total_epochs"])
            metric = float(message["metric"])
            metric_name = "accuracy" if project.task == "classify" else "mIoU"
            event_metrics = dict(message.get("metrics", {metric_name: metric}))
            for key in ("epoch_time_sec", "elapsed_time_sec"):
                if key in message and key not in event_metrics:
                    event_metrics[key] = message[key]
            if message.get("per_class"):
                context.emit("validation_classes", [epoch, message["per_class"]])
            if message.get("learning_rate") is not None:
                context.emit("lr_updated", [epoch, float(message["learning_rate"])])
            context.emit("epoch_finished", [epoch, float(message["train_loss"]),
                                              float(message["val_loss"]), event_metrics])
            context.emit("progress_updated", [epoch, total])
        elif isinstance(message, dict) and message.get("event") == "best_epoch_updated":
            context.emit("best_epoch_updated", [message["epoch"], message["train_loss"],
                                               message["val_loss"], message["metrics"]])
        else:
            context.emit("log_message", [str(message)])

    data_root = data.root
    from dataset.center_crop import configured_center_crop
    crop = configured_center_crop(cfg)
    if crop:
        from dataset.crop_dataset import prepare_crop_dataset
        data_root = prepare_crop_dataset(
            data.root, Path(project.project_dir) / "generated", project.task, crop,
            num_classes=data.num_classes, should_stop=context.cancelled,
            log=lambda message: context.emit("log_message", [message]),
        )
    weights = project.model.pretrained_weights or None
    resume = weights if str(cfg.training_mode).endswith("_resume") else None
    initial_weights = None if resume else weights
    augmentation = cfg.augmentation
    observation = {}
    observed = RunRecord(run_id=run_id)
    if cfg.layer_debug_enabled:
        from core.layer_debug_session import LayerDebugSession
        observation["observer"] = LayerDebugSession(
            cfg, run_dir, observed, lambda row: context.emit("layer_debug", [row]))
    best = train_builtin(model_id, data_root, num_classes=data.num_classes, **observation,
                         input_size=cfg.input_size, in_channels=cfg.in_channels,
                         epochs=cfg.epochs, batch_size=cfg.batch_size,
                         **({"num_workers": 0} if getattr(context, "replay_plan", {}).get("action") == "loss" else {}),
                         learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay,
                         optimizer_name=cfg.optimizer, scheduler_name=cfg.scheduler,
                         warmup_epochs=cfg.warmup_epochs,
                         early_stop_patience=cfg.early_stop_patience,
                         label_smoothing=(cfg.label_smoothing if project.task == "classify" else 0.0),
                         horizontal_flip=augmentation.horizontal_flip,
                         rotation=augmentation.rotation,
                         color_jitter=augmentation.color_jitter,
                         val_split=data.val_split,
                         freeze_backbone=project.model.freeze_backbone,
                         backbone_lr_mult=project.model.backbone_lr_mult,
                         unet_c2psa=cfg.unet_c2psa,
                         mask2former_num_queries=(cfg.mask2former_num_queries
                                                  if model_id == "mask2former_swin_small" else None),
                         output_dir=run_dir,
                         device=str(device),
                         use_amp=cfg.use_amp,
                         resume=resume, initial_weights=initial_weights,
                         pretrained=cfg.training_mode == "builtin_finetune",
                         selection_metric=cfg.selection_metric,
                         class_names=(list(data.class_names) if project.task == "segment" else None),
                         segmentation_loss=cfg.segmentation_loss,
                         normalization_mode=cfg.normalization_mode,
                         teacher_checkpoint=cfg.teacher_checkpoint or None,
                         distillation_alpha=cfg.distillation_alpha,
                         distillation_temperature=cfg.distillation_temperature,
                         class_weights=(cfg.class_weights if project.task == "segment" else "none"),
                         # 데스크톱에서 켜는 분할 패치 학습 (프로젝트 설정 그대로 전달)
                         patch_training=bool(getattr(cfg, "patch_training", False)) and project.task == "segment",
                         patches_per_image=int(getattr(cfg, "patches_per_image", 0)),
                         patch_scale=float(getattr(cfg, "patch_scale", 1.0)),
                         original_size_training=original_size,
                         # 데스크톱 요청만: 결함 클래스별 IoU와 '전부 배경' 경고를 로그에 (웹 로그는 그대로)
                         class_report=bool(class_report) and project.task == "segment",
                         # 데스크톱 요청만: 학습한 중앙 크롭을 체크포인트에 남겨 추론·내보내기가 같은 영역을 본다
                         # (이전에는 크롭 데이터로 학습하고 원본 전체를 추론했다). 웹 동작은 그대로.
                         center_crop=crop if class_report or original_size else None,
                         log=log, should_stop=context.cancelled)
    if not best.is_file():
        record = RunRecord(run_id=run_id, started_at=datetime.now().isoformat(),
                           finished_at=datetime.now().isoformat(), status="cancelled",
                           config_snapshot={"engine": "builtin", "model_id": model_id})
        project.runs.append(record)
        return record
    import torch
    checkpoint = torch.load(best, map_location="cpu", weights_only=False)
    training_state_path = run_dir / "training.json"
    training_state = (json.loads(training_state_path.read_text(encoding="utf-8"))
                      if training_state_path.is_file() else {})
    applied_training = training_state.get("training_config", {})
    if "unet_c2psa" in applied_training:
        cfg.unet_c2psa = applied_training["unet_c2psa"]
    metric = float(checkpoint.get("metric") or 0.0)
    best_epoch = int(training_state.get("best_epoch") or (int(checkpoint.get("epoch", 0)) + 1))
    completed_epochs = int(training_state.get("completed_epochs") or best_epoch)
    from core.model_selection import selection_policy
    metric_name = selection_policy(cfg, "builtin", project.task).metric
    full_history = training_state.get("metrics_history") or checkpoint.get("metrics_history") or []
    if full_history:
        metric_history = [float(item.get("selected_value", item["val_metric"])) for item in full_history]
        train_loss_history = [float(item["train_loss"]) for item in full_history]
        val_loss_history = [float(item["val_loss"]) for item in full_history]
    else:
        metric_history = [float(item.get("selected_value", item["metric"])) for item in history]
        train_loss_history = [float(item["train_loss"]) for item in history]
        val_loss_history = [float(item["val_loss"]) for item in history]
    metrics_history = {
        "train_loss": train_loss_history,
        "val_loss": val_loss_history,
        metric_name: metric_history,
    }
    records = full_history or history
    metrics_history["epoch"] = [int(item["epoch"]) for item in records]
    metric_keys = set.union(*(set(item.get("metrics", {})) for item in records)) if records else set()
    for name in sorted(metric_keys - {"train_loss", "val_loss", metric_name}):
        metrics_history[name] = [item.get("metrics", {}).get(name) for item in records]
    for name in ("epoch_time_sec", "elapsed_time_sec"):
        if any(name in item for item in records):
            metrics_history[name] = [item.get(name) for item in records]
    lr_history = ([item.get("learning_rate") for item in records]
                  if any("learning_rate" in item for item in records) else [])
    best_row = next((item for item in records if item["epoch"] == best_epoch), {})
    best_eval = ({"task": project.task, "per_class": best_row["per_class"]}
                 if best_row.get("per_class") else {})
    policy = selection_policy(cfg, "builtin", project.task)
    named_checkpoint, selection = publish_best(
        best, run_dir, metrics_history, epoch=best_epoch, metric=metric_name, value=metric,
        direction=policy.direction, engine="builtin", task=project.task,
        policy="native_adapter_strict_improvement", formula=policy.formula,
        hyperparameters=training_hyperparameters(
            project, engine="builtin",
            effective={"device": str(device), "model_id": model_id,
                       "use_amp": applied_training.get("use_amp", False),
                       "input_size": training_state.get("input_size", cfg.input_size),
                       "center_crop": crop},
            applied=applied_training,
        ))
    record = RunRecord(run_id=run_id, started_at=datetime.now().isoformat(),
                       finished_at=datetime.now().isoformat(), status=(
                           "cancelled" if context.cancelled() else "completed"),
                       epochs_done=completed_epochs, best_metric=metric, best_epoch=best_epoch,
                       best_metric_name=metric_name, checkpoint_path=named_checkpoint,
                       metrics_history=metrics_history, lr_history=lr_history, eval_results=best_eval,
                       config_snapshot={"engine": "builtin", "model_id": model_id,
                                        "training": applied_training, **observed.config_snapshot,
                                        "center_crop": crop, "best_selection": selection})
    project.runs.append(record)
    context.emit("training_finished", [metric, best_epoch, named_checkpoint])
    return record


def _train_upstream_project(context, project, device):
    """Train the shipped LibreYOLO/RT-DETRv4 family without a CSP fallback."""
    from models.upstream_models import upstream_model_ids, get_upstream_spec
    from train.upstream import train_upstream_model
    model_id = project.model.model_id
    if model_id not in upstream_model_ids():
        return None
    from core.project import ProjectManager, RunRecord
    from core.training_artifacts import publish_best, training_hyperparameters
    cfg, data = project.training, project.data
    run_id = ProjectManager.new_run_id(task=project.task, model_name=model_id,
                                       input_size=cfg.input_size, project_dir=project.project_dir,
                                       original_size=cfg.original_size_training)
    run_dir = Path(project.project_dir) / "runs" / run_id
    history = []
    if project.task == "detect":
        from core.metrics import DETECTION_CONFIDENCE, DETECTION_MATCH_IOU
        detection_evaluation = {"unit": "patch" if cfg.patch_training else "image", "split": "val",
                                "protocol": "coco", "confidence": DETECTION_CONFIDENCE, "iou": DETECTION_MATCH_IOU}
    else:
        detection_evaluation = None

    def progress(event):
        if event.get("event") == "training_started":
            context.emit("progress_updated", [max(0, int(event["epoch"]) - 1), int(event["total_epochs"])])
            context.emit("log_message", [f"native worker 준비 완료: {event['family']}/{event['size']} | {event['total_epochs']} epochs"])
            return
        if event.get("event") == "training_exception":
            context.emit("log_message", ["native worker 오류: " + event["message"]])
            return
        if event.get("event") == "dataset_prepared":
            automatic = event.get("automatic_classes", [])
            suffix = f" | 자동 검증 분할: {', '.join(automatic)}" if automatic else ""
            context.emit("log_message", [
                "LibreYOLO 데이터 준비: train {}장, val {}장{}".format(
                    event["train_images"], event["val_images"], suffix,
                )
            ])
            return
        if event.get("event") == "preprocessing_configured":
            context.emit("log_message", [event["message"]])
            return
        if event.get("event") != "epoch_finished":
            return
        history.append(dict(event))
        metrics = dict(event.get("metrics", {}))
        metrics.setdefault(event.get("metric_name", "metric"), event["metric"])
        metrics["epoch_time_sec"] = event.get("epoch_time_sec", 0.0)
        metrics["elapsed_time_sec"] = event.get("elapsed_time_sec", 0.0)
        if event.get("detection_per_class"):
            context.emit("validation_classes", [int(event["epoch"]), event["detection_per_class"]])
        context.emit("epoch_finished", [int(event["epoch"]), float(event["train_loss"]),
                                        float(event["val_loss"]), metrics])
        if event.get("learning_rate") is not None:
            context.emit("lr_updated", [int(event["epoch"]), float(event["learning_rate"])])
        if event.get("is_best"):
            display = ({**metrics, "detection_evaluation": detection_evaluation,
                        "detection_per_class": event.get("detection_per_class", [])}
                       if detection_evaluation else metrics)
            context.emit("best_epoch_updated", [int(event.get("best_epoch") or event["epoch"]),
                                                 float(event["train_loss"]), float(event["val_loss"]), display])
        context.emit("progress_updated", [int(event["epoch"]), int(event["total_epochs"])])
        context.emit("log_message", [f"Epoch {event['epoch']}/{event['total_epochs']} | train={event['train_loss']:.5f} | val={event['val_loss']:.5f} | {event['metric_name']}={event['metric']:.5f} | {event['epoch_time_sec']:.1f}s"])

    spec = get_upstream_spec(model_id)
    mode = str(cfg.training_mode)
    source = project.model.pretrained_weights or None
    if detection_evaluation:
        context.emit("log_message", [
            "객체 탐지 검증: " + ("패치 단위" if cfg.patch_training else "이미지 단위")
            + " · Best는 mAP@0.50–0.95 · Precision/Recall은 점수 0.25 및 IoU 0.50"
        ])
    context.emit("log_message", [f"기본 native 모델 학습: {spec.family}/{spec.size}"])
    from dataset.center_crop import configured_center_crop
    # LibreYOLO creates temporary validation config under relative runs/val.
    with TemporaryDirectory(prefix="native-val-", dir=context.directory) as validation_dir, chdir(validation_dir):
        result = train_upstream_model(
            model_id, original_size_training=cfg.original_size_training, data_root=data.root, class_names=list(data.class_names), output_dir=run_dir,
            epochs=cfg.epochs, batch_size=cfg.batch_size, learning_rate=cfg.learning_rate,
            device=str(device), weights=source, pretrained=mode == "upstream_finetune", resume=mode == "upstream_resume",
            use_amp=cfg.use_amp, patience=cfg.early_stop_patience,
            val_split=data.val_split, seed=0, emit=progress,
            center_crop=configured_center_crop(cfg),
            augmentation={key: getattr(cfg.augmentation, key) for key in ("horizontal_flip", "rotation", "color_jitter")},
            patch_training=cfg.patch_training, patch_scale=cfg.patch_scale, patches_per_image=cfg.patches_per_image,
            small_object_coverage=getattr(cfg, "small_object_coverage", False))
    checkpoint = result.get("best_checkpoint")
    if not checkpoint and spec.task != "detect":
        checkpoint = result.get("last_checkpoint")
    if not checkpoint or not Path(checkpoint).is_file():
        raise RuntimeError("학습 결과에 Best 에폭의 체크포인트가 없습니다.")
    metric_name = (history[-1].get("metric_name", "metric") if history else "metric")
    best_epoch = int(result.get("best_epoch") or 0)
    selected = next((event for event in history if int(event["epoch"]) == best_epoch), None)
    best_metric = result.get("best_metric")
    if best_metric is None:
        best_metric = result.get("best_mAP50_95")
    if selected is not None:
        metric_name = selected["metric_name"]
        best_metric = selected["metric"]
    if best_epoch < 1 or best_metric is None:
        raise RuntimeError("저장된 Best 에폭과 평가 점수를 확인할 수 없습니다.")
    best_metric = float(best_metric)
    best_eval = {}
    if detection_evaluation:
        metric_name = "mAP_50_95"
        saved = result.get("best_validation") or {}
        if saved.get("epoch") != best_epoch:
            saved = {}
        best_eval = {**saved.get("metrics", {}), **(selected or {}).get("metrics", {}),
                     "mAP_50_95": best_metric, "task": "detect", "detection_evaluation": detection_evaluation,
                     "per_class": (selected or {}).get("detection_per_class", saved.get("per_class", []))}
    metrics_history = {"train_loss": [float(item["train_loss"]) for item in history],
                       "epoch": [int(item["epoch"]) for item in history],
                       "val_loss": [float(item["val_loss"]) for item in history],
                       metric_name: [float(item["metric"]) for item in history],
                       "epoch_time_sec": [float(item.get("epoch_time_sec", 0.0)) for item in history],
                       "elapsed_time_sec": [float(item.get("elapsed_time_sec", 0.0)) for item in history]}
    metric_keys = set.union(*(set(item.get("metrics", {})) for item in history)) if history else set()
    for name in sorted(metric_keys - {"epoch_time_sec", "elapsed_time_sec", metric_name}):
        metrics_history[name] = [item.get("metrics", {}).get(name) for item in history]
    direction = "min" if "loss" in metric_name.lower() else "max"
    named_checkpoint, selection = publish_best(
        checkpoint, run_dir, metrics_history, epoch=best_epoch, metric=metric_name, value=best_metric,
        direction=direction, engine="upstream", task=project.task,
        policy="upstream_native_is_best", formula=metric_name,
        evaluation_metrics=best_eval,
        hyperparameters=training_hyperparameters(
            project, engine="upstream",
            effective={"device": str(device), "model_id": model_id,
                       "input_size": result.get("input_size", spec.input_size), "use_amp": cfg.use_amp},
            applied={"pretrained": mode == "upstream_finetune",
                     "resume": mode == "upstream_resume", "val_split": data.val_split,
                     "seed": 0, "augmentation": result.get("applied_augmentation", {}),
                     "patch_training": cfg.patch_training, "patch_scale": cfg.patch_scale,
                     "small_object_coverage": result.get("small_object_coverage", False),
                     "patches_per_image": 0 if spec.task == "classify" else cfg.patches_per_image,
                     "image_batch": 1 if cfg.patch_training and spec.task == "classify" else cfg.batch_size,
                     "evaluation_unit": "patch" if cfg.patch_training and spec.task == "detect" else "image"},
        ))
    record = RunRecord(run_id=run_id, started_at=datetime.now().isoformat(),
                       finished_at=datetime.now().isoformat(), status="completed",
                       epochs_done=len(history), best_metric=best_metric, best_epoch=best_epoch,
                       best_metric_name=metric_name, checkpoint_path=named_checkpoint,
                       metrics_history=metrics_history, eval_results=best_eval,
                       config_snapshot={"engine": "upstream", "model_id": model_id,
                                        "upstream_family": spec.family, "upstream_size": spec.size,
                                        "upstream_result": result, "best_selection": selection})
    project.runs.append(record)
    if best_eval:
        context.emit("eval_finished", [best_eval])
    context.emit("training_finished", [best_metric, best_epoch, named_checkpoint])
    return record


def _train_sam2_project(context, project, device):
    """Run the shipped SAM2 prompt-mask adapter instead of Custom CSP."""
    from core.training_modes import SAM2_ADAPTER_IDS
    from core.training_artifacts import publish_best, training_hyperparameters
    model_id = project.model.model_id
    if model_id not in SAM2_ADAPTER_IDS:
        return None
    if project.training.training_mode not in {"sam2_finetune", "sam2_transfer"}:
        raise RuntimeError("SAM2는 '기본 제공 가중치로 미세조정' 또는 '로컬 미세조정 체크포인트' 모드로 실행하세요.")
    from core.project import ProjectManager, RunRecord
    from train.sam2_trainer import train_sam2
    cfg, data = project.training, project.data
    run_id = ProjectManager.new_run_id(task=project.task, model_name=model_id,
                                       input_size=1024, project_dir=project.project_dir,
                                       original_size=cfg.original_size_training)
    run_dir = Path(project.project_dir) / "runs" / run_id
    history = []

    def progress(event):
        if event.get("event") == "dataset_validated":
            if event.get("unlabeled"):
                context.emit("log_message", [event["unlabeled"]])
            for split, summary in (("train", event["train"]), ("val", event["val"])):
                context.emit("log_message", [
                    f"SAM2 {split} 마스크 확인: {summary['images']}장 | "
                    f"전경 라벨 {summary['foreground_class_ids']}"
                ])
            return
        if event.get("event") == "training_started":
            context.emit("progress_updated", [0, int(event["total_epochs"])])
            size = event.get("input_size", 1024)
            dimensions = f"{size[1]}×{size[0]}" if isinstance(size, (tuple, list)) else f"{size}×{size}"
            context.emit("log_message", [
                f"SAM2.1 native worker 준비 완료: {event['size']} | {dimensions} 입력 | "
                "image encoder 고정, prompt encoder·mask decoder 학습"
            ])
            return
        if event.get("event") != "epoch_finished":
            return
        history.append(dict(event))
        metrics = dict(event.get("metrics", {}))
        metrics["epoch_time_sec"] = event.get("epoch_time_sec", 0.0)
        metrics["elapsed_time_sec"] = event.get("elapsed_time_sec", 0.0)
        context.emit("epoch_finished", [int(event["epoch"]), float(event["train_loss"]),
                                        float(event["val_loss"]), metrics])
        context.emit("lr_updated", [int(event["epoch"]), float(event["learning_rate"])])
        if event.get("is_best"):
            context.emit("best_epoch_updated", [int(event["best_epoch"]), float(event["train_loss"]),
                                                 float(event["val_loss"]), metrics])
        context.emit("progress_updated", [int(event["epoch"]), int(event["total_epochs"])])
        context.emit("log_message", [
            f"Epoch {event['epoch']}/{event['total_epochs']} | train={event['train_loss']:.5f} | "
            f"val={event['val_loss']:.5f} | prompt_dice={event['metric']:.5f} | "
            f"{event['epoch_time_sec']:.1f}s"
        ])

    source = project.model.pretrained_weights if cfg.training_mode == "sam2_transfer" else None
    result = train_sam2(
        model_id, data.root, original_size_training=cfg.original_size_training, output_dir=run_dir, epochs=cfg.epochs, batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay, device=str(device),
        use_amp=cfg.use_amp, input_size=1024, class_names=list(data.class_names), initial_checkpoint=source,
        horizontal_flip=cfg.augmentation.horizontal_flip, rotation=cfg.augmentation.rotation,
        color_jitter=cfg.augmentation.color_jitter, emit=progress, should_stop=context.cancelled,
    )
    checkpoint = result.get("best_checkpoint") or result.get("last_checkpoint")
    if not checkpoint or not Path(checkpoint).is_file():
        raise RuntimeError("SAM2 학습이 best.pt 또는 last.pt를 만들지 않았습니다.")
    metric_name = "prompt_dice"
    metrics_history = {
        "epoch": [int(item["epoch"]) for item in history],
        "train_loss": [float(item["train_loss"]) for item in history],
        "val_loss": [float(item["val_loss"]) for item in history],
        metric_name: [float(item["metric"]) for item in history],
        "prompt_iou": [float(item["metrics"]["prompt_iou"]) for item in history],
        "epoch_time_sec": [float(item.get("epoch_time_sec", 0.0)) for item in history],
        "elapsed_time_sec": [float(item.get("elapsed_time_sec", 0.0)) for item in history],
    }
    named_checkpoint, selection = publish_best(
        checkpoint, run_dir, metrics_history, epoch=int(result.get("best_epoch") or 0),
        metric=metric_name, value=float(result.get("best_metric") or 0.0), direction="max",
        engine="sam2", task="segment", policy="prompt_dice_strict_improvement", formula="Prompt Dice",
        hyperparameters=training_hyperparameters(
            project, engine="sam2",
            effective={"device": str(device), "model_id": model_id,
                       "input_size": result.get("input_size", 1024), "use_amp": cfg.use_amp},
            applied={"image_encoder_frozen": True,
                     "trained_modules": ["prompt_encoder", "mask_decoder"]},
        ))
    record = RunRecord(
        run_id=run_id, started_at=datetime.now().isoformat(), finished_at=datetime.now().isoformat(),
        status="cancelled" if result.get("cancelled") else "completed", epochs_done=len(history),
        best_metric=float(result.get("best_metric") or 0.0), best_epoch=int(result.get("best_epoch") or 0),
        best_metric_name=metric_name, checkpoint_path=named_checkpoint, metrics_history=metrics_history,
        config_snapshot={
            "engine": "sam2", "model_id": model_id, "input_size": result.get("input_size", 1024),
            "training_contract": "semantic-mask-to-positive-point-object-mask-v1",
            "frozen_modules": ["image_encoder"], "sam2_result": result, "best_selection": selection,
        },
    )
    project.runs.append(record)
    context.emit("training_finished", [record.best_metric, record.best_epoch, named_checkpoint])
    return record


def train(context, payload):
    from core.project import ProjectManager
    from core.training_engine import TrainingEvents
    from core.trainer import TrainWorker
    from core.patchcore_trainer import PatchCoreWorker
    project = restore_project(payload["project"])
    from core.training_modes import validate_training_options
    validate_training_options(project)
    container_spec = _container_model_spec(project)
    if container_spec is not None:
        # A pack request has a different result/event contract and must go
        # through ``/api/jobs/model-pack/{operation}``.  Failing here is safer
        # than silently training the selected Re-DETR/SAM2/LibreYOLO ID with
        # the legacy Custom CSP engine.
        raise RuntimeError(
            f"{container_spec.display_name}은 일반 train 작업에서 실행할 수 없습니다. "
            "설치된 모델 팩 경로로 pack_train 작업을 사용하세요."
        )
    if payload.get("prepare_weights"):
        from studio_bridge.training import training_asset_id
        from studio_bridge.weights import prepare_weight

        asset_id = training_asset_id(project, project.training.training_mode)
        if asset_id and prepare_weight(context, asset_id) is None:
            return {"status": "cancelled", "output": {"runs": []}}
    from core.device_manager import get_device_manager
    from core.accelerator import runtime_report
    device = get_device_manager().get_device(project.training.device)
    context.emit("log_message", [f"학습 장치 검사: 요청={project.training.device}, 실제={device}"])
    runtime = runtime_report(str(device), check=True)
    if runtime.get("error"):
        raise RuntimeError("학습 장치 연산 검사 실패: " + runtime["error"])
    context.emit("log_message", [f"실행 장치: {runtime['name']} | PyTorch {runtime['torch']} | CUDA {runtime['cuda_runtime'] or '없음'}"])
    if runtime.get("backward_checked"):
        context.emit("log_message", ["GPU 합성곱과 역전파 검사 통과"])
    from studio_bridge.experiments import begin, finish
    provenance, started = begin(context, payload, project, runtime)
    context.replay_plan = payload.get("replay_plan", {})
    before = len(project.runs)
    config = {key: payload["project"][key] for key in ("task", "data", "model", "training")}
    builtin_record = _train_builtin_project(context, project, device, class_report=bool(payload.get("class_report")))
    upstream_record = None if builtin_record is not None else _train_upstream_project(context, project, device)
    sam2_record = None if builtin_record is not None or upstream_record is not None else _train_sam2_project(context, project, device)
    if builtin_record is not None or upstream_record is not None or sam2_record is not None:
        engine = None
    elif project.task == "anomaly" and project.training.anomaly_method == "patchcore":
        engine_class = PatchCoreWorker
    elif project.training.training_mode.startswith("efficientnet"):
        from core.efficientnet_trainer import EfficientNetTrainWorker
        engine_class = EfficientNetTrainWorker
    else:
        engine_class = TrainWorker
    if builtin_record is None and upstream_record is None and sam2_record is None:
        engine = engine_class(project, signals=TrainingEvents(context.emit), should_stop=context.cancelled)
        engine.run()
    if (builtin_record is not None or upstream_record is not None or sam2_record is not None or
            getattr(engine, "engine_name", None) == "efficientnet"):
        config.update(training=asdict(project.training), model=asdict(project.model), data=asdict(project.data))
    for record in project.runs[before:]:
        provenance = finish(project, record, provenance, started, device)
        if not provenance["stable"]:
            context.emit("log_message", ["학습 중 원본·정답이 변경돼 동일 데이터 비교와 재실행을 차단합니다."])
        record.config_snapshot = {**config, **record.config_snapshot, "runtime": runtime,
                                  "experiment": provenance,
                                  "requested_config": {key: payload["project"][key]
                                                       for key in ("task", "data", "model", "training")},
                                  "job_id": context.directory.name,
                                  "checkpoint_sha256": digest(record.checkpoint_path)
                                  if record.checkpoint_path and Path(record.checkpoint_path).is_file() else None}
    write_json(context.directory / "project_result.json", {**asdict(project), "filepath": payload["project"]["filepath"]})
    if digest(payload["project"]["filepath"]) != payload["project_digest"]:
        raise RuntimeError("외부에서 프로젝트 파일 변경됨. 작업 폴더의 project_result.json에 학습 기록 보존")
    if payload.get("persist_project", True):
        ProjectManager.save(project, payload["project"]["filepath"])
    if context.failure:
        raise RuntimeError(context.failure)
    status = project.runs[-1].status if len(project.runs) > before else "cancelled" if context.cancelled() else "failed"
    return {"status": status, "output": {"runs": [asdict(run) for run in project.runs[before:]]}}


def _inference_inputs(payload):
    """Check reused images while recording the normal input manifest, without a second read."""
    paths = payload["images"]
    expected = payload.get("expected_image_hashes")
    if expected is not None and (not isinstance(expected, list) or len(expected) != len(paths)):
        raise ValueError("추론 입력 개수와 이전 검사 기록이 다릅니다.")
    entries = []
    for i, path in enumerate(paths):
        try:
            stat = Path(path).stat()
            sha = digest(path)
        except OSError as exc:
            raise ValueError(f"원본 이미지를 읽을 수 없습니다. 파일을 다시 열어 주세요. {path}") from exc
        previous = None if expected is None else expected[i]
        if previous is not None and previous != sha:
            raise ValueError(f"검사 후 원본이 변경되었습니다. 파일을 다시 열어 주세요. {path}")
        entries.append({"path": path, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha})
    return entries


def infer(context, payload):
    import numpy as np
    from core.device_manager import get_device_manager
    from core.inference_loading import load_inference_engine
    from core.inference_timing import batch_stage_summary
    from core.inference_review import source_class
    device = get_device_manager().get_device(payload.get("device", "cpu"))
    if Path(payload["weights"]).suffix.lower() in {".onnx", ".json", ".dvsenc"}:
        from core.deployed_inference import DeployedInference

        if device.type != "cpu":
            raise ValueError("이 데스크톱 ONNX 실행기는 CPU를 사용합니다.")
        engine = DeployedInference(payload["weights"], key_path=payload.get("key_path"),
                                   runtime=payload.get("runtime", "auto"), threads=payload.get("threads", 4),
                                   input_region=payload.get("input_region"), segment_review=payload.get("segment_review"))
    else:
        engine = load_inference_engine(payload["weights"], device=device, gradcam=payload.get("gradcam", True),
                                       input_region=payload.get("input_region"), runtime=payload.get("runtime", "auto"),
                                       threads=payload.get("threads", max(1, min(4, os.cpu_count() or 1))),
                                       # 데스크톱 추론만 보내는 분할 결함 분석·SAM2 자동 분할 설정. 웹 요청에는 없다.
                                       segment_review=payload.get("segment_review"), sam2=payload.get("sam2"))
    from core.segmentation_evaluation import project_snapshot
    engine._evaluation_project = project_snapshot(payload.get("project"))
    if callable(getattr(engine, "prepare", None)):
        engine.prepare()
    if getattr(engine, "runtime_warning", ""):
        context.emit("log_message", [engine.runtime_warning])
    root = context.directory / "results"
    root.mkdir(exist_ok=True)
    results = []
    write_json(context.directory / "input_manifest.json", {"weights": payload["weights"],
        "input_region": engine.input_region,
        "weights_sha256": digest(payload["weights"]), "project_path": payload.get("project", {}).get("filepath"),
        "images": _inference_inputs(payload)})
    started = time.perf_counter()
    try:
        for index, path in enumerate(payload["images"]):
            if context.cancelled():
                break
            arrays = {}
            if payload.get("capture_masks"):
                engine._capture_ground_truth = lambda target: arrays.__setitem__("ground_truth", target)
            result = engine.infer(path)
            record = {**asdict(result), "index": index, "source_class": source_class(path, payload.get("project"))}
            if engine._current_preview_rgb is not None:
                arrays["preview"] = engine._current_preview_rgb
            if result.status != "error" and (engine._heatmap_cache is None or engine._heatmap_cache.get("original") is None):
                original = getattr(engine, "_original_preview_rgb", None)
                if original is None:
                    from PIL import Image
                    from core.image_display import display_rgb
                    with Image.open(path) as source:
                        original = display_rgb(np.array(source.convert("RGB") if source.mode == "P" else source))
                arrays["original"] = original
            label_map = getattr(engine, "_current_label_map", None)
            if payload.get("capture_masks") and label_map is not None:
                arrays["labels"] = label_map
            cache = engine._heatmap_cache
            if cache is not None:
                if cache.get("image_path", path) != path:
                    raise ValueError("원본/반응 맵과 추론 결과의 이미지 경로가 다릅니다")
                for key in ("original", "activation", "base_image", "valid_mask"):
                    if cache.get(key) is not None:
                        arrays[key] = cache[key]
                record["heatmap"] = {"kind": cache["kind"], "info": cache["info"],
                                     "detections": cache.get("detections")}
            record["info"] = engine.info
            record["cache_ready"] = False
            temporary = root / f"{index}.tmp"
            # 큰 이미지 배열 저장에 실패해도 이미 계산한 판정/시간은 보존한다.
            write_json(root / f"{index}.json", record)
            try:
                with temporary.open("wb") as stream:
                    np.savez(stream, **arrays)
                os.replace(temporary, root / f"{index}.npz")
                from PIL import Image
                thumb = arrays.get("preview", arrays.get("original"))
                if thumb is not None:
                    preview = Image.fromarray(thumb)
                    preview.thumbnail((256, 256))
                    preview.save(root / f"{index}.thumb.png")
                record["cache_ready"] = True
                write_json(root / f"{index}.json", record)
            except OSError as exc:
                record["cache_error"] = f"미리보기 저장 실패: {exc}"
                record.pop("heatmap", None)
                write_json(root / f"{index}.json", record)
                raise RuntimeError(record["cache_error"]) from exc
            finally:
                with suppress(OSError):
                    temporary.unlink()
            results.append(result)
            context.emit("inference_result", [record])
            context.emit("progress_updated", [index + 1, len(payload["images"])])
    finally:
        if engine._gradcam is not None:
            engine._gradcam.release()
    errors = sum(result.status == "error" for result in results)
    output = {"completed": len(results), "total": len(payload["images"]), "errors": errors,
              "image_path": payload["images"][0] if len(payload["images"]) == 1 else None,
              "input_region": engine.input_region,
              "elapsed_sec": time.perf_counter() - started,
              "inference_summary": batch_stage_summary(results, "inference"),
              "gradcam_summary": batch_stage_summary(results, "gradcam")}
    return {"status": "cancelled" if context.cancelled() else "failed" if results and errors == len(results) else "completed",
            "error": "모든 이미지 추론 실패" if results and errors == len(results) else "", "output": output}


def export(context, payload):
    from export.export_onnx import export_checkpoint
    if context.cancelled():
        return {"status": "cancelled"}
    validation_dir = None
    if payload.get("dataset_validation"):
        from export.classification_export_validation import collect_images
        validation_dir = payload.get("validation_dir")
        if not validation_dir:
            data = payload.get("project", {}).get("data", {})
            for split in ("val_dir", "test_dir", "train_dir"):
                folder = data.get(split)
                if not folder:
                    continue
                try:
                    collect_images(folder, data.get("class_names", []))
                except (ValueError, OSError):
                    continue
                validation_dir = folder
                break
        if not validation_dir:
            raise ValueError("실제 이미지 ONNX 출력 검증에는 이미지가 1장 이상 있는 비교 경로가 필요합니다")
        context.emit("log_message", [f"실제 이미지 비교 폴더: {validation_dir}"])
    project = payload.get("project", {})
    project_task = project.get("task")
    selected_checkpoint = payload.get("selected_checkpoint") is True
    model_id = str(project.get("model", {}).get("model_id", ""))
    sam2_model_id = model_id if not selected_checkpoint and project_task == "segment" and model_id.startswith("sam2_hiera_") else ""
    log = lambda line: context.emit("log_message", [line])
    overrides = payload.get("overrides")
    merge_with = payload.get("merge_with")
    if merge_with:
        from export.merge_segmenters import export_merged

        if selected_checkpoint and project_task != "segment":
            raise ValueError("분할 프로젝트에서 분할 체크포인트를 선택하세요.")
        if payload.get("precision", "float32") != "float32" or payload.get("dynamic_batch"):
            raise ValueError("분할 모델 병합은 고정 배치 FP32로 내보내세요.")
        def merge(path):
            return export_merged(payload["weights"], merge_with, path, region=(overrides or {}).get("region_size"),
                                 opset_version=payload.get("opset", 17), verify=True, log=log)
        if payload.get("encryption_key_path"):
            from export.model_crypto import encrypted_export

            result = encrypted_export(merge, payload["output"], payload["encryption_key_path"], log=log)
        else:
            result = merge(payload["output"])
        return {"status": "completed", "output": {**result, "merged": True, "verification": "passed"}}
    result = export_checkpoint(payload["weights"], payload["output"],
                               opset_version=payload.get("opset", 17),
                               dynamic_batch=payload.get("dynamic_batch", False), verify=True,
                               simplify=payload.get("simplify", False), overrides=overrides,
                               validation_dir=validation_dir,
                               allow_precision_fallback=payload.get("allow_precision_fallback", False),
                               encryption_key_path=payload.get("encryption_key_path") or None,
                               precision=payload.get("precision", "float32"),
                               calibration_dir=payload.get("calibration_dir") or None,
                               calibration_count=payload.get("calibration_count", 16),
                               sam2_model_id=sam2_model_id,
                               expected_task=project_task if selected_checkpoint else None,
                               log=log)
    validation = result.get("classification_validation")
    if validation:
        selected = validation["selected"]
        if validation["policy"] == "classification_dataset_v1":
            message = (f"실제 이미지 {validation['image_count']}장 검증 통과. 전처리+추론+후처리 "
                       f"중앙값 {selected['pipeline_median_ms']:.2f}ms / p95 {selected['pipeline_p95_ms']:.2f}ms / "
                       f"최대 {selected['pipeline_max_ms']:.2f}ms. "
                       f"관측 8ms 목표: {'충족' if validation['target_met'] else '미달'} (파일 디코딩 제외)")
        else:
            message = (f"결정론적 합성 입력 {validation['probe_count']}개에서 top-1·확률·판정 마진 검증 통과. "
                       f"모델 추론 중앙값 {selected['model_median_ms']:.2f}ms. 실제 이미지 자료는 검증하지 않음")
        context.emit("log_message", [message])
    return {"status": "completed", "output": result}


def model_pack_operation(context, payload):
    """Run one train/infer/export command in an installed Docker model pack.

    The request is JSON metadata; large images, checkpoints, and results stay
    in the mounted data/work directories.  The pack process is long-lived for
    this operation and is always closed on the way out.
    """
    from core.model_pack_worker import ModelPackWorker

    operation = payload.get("operation")
    if operation not in {"train", "infer", "export"}:
        raise ValueError("model pack operation must be train, infer, or export")
    if context.cancelled():
        return {"status": "cancelled"}
    worker = ModelPackWorker.from_installed_pack(
        payload["pack_dir"], data_dir=payload["data_dir"], work_dir=payload["work_dir"],
        cpus=payload.get("cpus", 4), memory=payload.get("memory", "8g"),
        name=payload.get("container_name"))
    try:
        worker.start()
        hello = worker.json_request("hello")
        context.emit("log_message", [f"모델 팩 worker 준비: {worker.model_id}"])
        # Keep the lifecycle explicit even for packs that use the protocol's
        # default no-op handler.  A pack may validate its dataset/checkpoint
        # here and fail before a long train/export operation starts.
        prepared = worker.json_request("prepare", {
            "operation": operation,
            "data_dir": str(payload["data_dir"]),
            "work_dir": str(payload["work_dir"]),
            "request": payload.get("request", {}),
        })
        context.emit("model_pack_prepared", [prepared])
        if context.cancelled():
            try:
                worker.json_request("cancel")
            except Exception:
                pass
            return {"status": "cancelled"}
        result = worker.json_request(operation, payload.get("request", {}))
        context.emit("model_pack_result", [result])
        return {"status": "completed", "output": {"hello": hello, "prepared": prepared, "result": result}}
    finally:
        worker.close()


def pack_train(context, payload):
    return model_pack_operation(context, {**payload, "operation": "train"})


def pack_infer(context, payload):
    return model_pack_operation(context, {**payload, "operation": "infer"})


def pack_export(context, payload):
    return model_pack_operation(context, {**payload, "operation": "export"})


def defects(context, payload):
    from gen.defect_workflow import generate_candidates
    return generate_candidates(context, payload, restore_project(payload["project"]))


def defect_publish(context, payload):
    from gen.defect_workflow import publish_candidates
    return publish_candidates(context, payload, restore_project(payload["project"]))


def delete_class(context, payload):
    from core.class_management import ClassManager
    project = restore_project(payload["project"])
    if digest(payload["project"]["filepath"]) != payload["project_digest"]:
        raise ValueError("외부에서 프로젝트 변경됨. 다시 열고 삭제 내용 확인 필요")
    preview = ClassManager.preview_delete(project, payload["class_name"])
    current = hashlib.sha256(json.dumps(json_value(asdict(preview)), sort_keys=True).encode()).hexdigest()
    if current != payload["preview_digest"]:
        raise ValueError("미리보기 이후 데이터 변경. 클래스 삭제 내용을 다시 확인 필요")
    if context.cancelled():
        return {"status": "cancelled"}
    keep_drawings = payload.get("keep_drawings", False)
    if type(keep_drawings) is not bool:
        raise ValueError("그리기 기록 보존 여부에는 true 또는 false를 지정하세요.")
    archive = ClassManager.delete(project, payload["class_name"], preview=preview, keep_drawings=keep_drawings)
    return {"status": "completed", "output": {"archive": archive}}



def inspect_model(context, payload):
    from core.device_manager import get_device_manager
    from core.inference_loading import load_inference_engine
    device = get_device_manager().get_device(payload.get("device", "cpu"))
    engine = load_inference_engine(payload["weights"], device=device, gradcam=False)
    task = ("anomaly" if engine._patchcore_model is not None else
            engine._upstream_task if getattr(engine, "_upstream_model", None) is not None else
            "segment" if getattr(engine, "_sam2_predictor", None) is not None else
            getattr(engine.model, "task", "classify"))
    from core.upstream_gradcam import supports_upstream_gradcam
    gradcam_supported = (supports_upstream_gradcam(engine._upstream_model, task)
                         if engine._upstream_model is not None else engine.model is not None)
    return {"status": "completed", "output": {"class_names": list(engine.class_names or []),
        "input_size": engine._input_size, "task": task, "weights": payload["weights"],
        "center_crop": engine._center_crop,
        "device": str(engine._infer_device), "anomaly_threshold": engine._anomaly_threshold,
        "patchcore": engine._patchcore_model.get_info() if engine._patchcore_model is not None else None,
        "upstream": getattr(engine, "_upstream_model", None) is not None,
        "gradcam_supported": gradcam_supported,
        "preprocessing_policy": getattr(engine._upstream_model, "studio_input_policy", None),
        "preprocessing_migrated": bool(getattr(engine._upstream_model, "studio_legacy_preprocessing", False)),
        "sam2": getattr(engine, "_sam2_model_id", None),
        "tiling": getattr(engine, "_tiling", None),
        "weights_sha256": digest(payload["weights"])}}


def dataset_edit(context, payload):
    from core.dataset_editor import edit_dataset
    project = restore_project(payload["project"])
    if digest(payload["project"]["filepath"]) != payload["project_digest"]:
        raise ValueError("외부에서 프로젝트 변경됨. 다시 열기 필요")
    result = edit_dataset(project, cancelled=context.cancelled, **payload["edit"])
    return {"status": "completed", "output": result}


def datagen_manage(context, payload):
    from studio_bridge.synthesis_page import datagen_manage as manage
    return manage(context, payload)


def datagen_train(context, payload):
    from gen.datagen_learning import train
    from gen.datagen_store import DataGenStore
    project = restore_project(payload["project"])
    with exclusive_file(Path.home() / ".deep-vision-studio-datagen" / "compute.lock"), exclusive_file(DataGenStore(project).root / "compute.lock"):
        return train(context, payload, project)


def datagen_generate(context, payload):
    from gen.datagen_learning import generate
    from gen.datagen_store import DataGenStore
    project = restore_project(payload["project"])
    with exclusive_file(Path.home() / ".deep-vision-studio-datagen" / "compute.lock"), exclusive_file(DataGenStore(project).root / "compute.lock"):
        return generate(context, payload, project)



def seg_synthesis(context, payload):
    from gen.segmentation_synthesis_store import SynthesisStore, SynthesisAnalysisError
    import cv2
    cv2.setNumThreads(2)
    store = SynthesisStore(restore_project(payload["project"]))
    values = {k: v for k, v in payload.items() if k not in {"project", "operation", "threads"}}
    operation = payload["operation"]
    if operation not in {"analyze", "generate", "save_images", "publish"}:
        raise ValueError("SEG 합성 작업 종류 오류")
    try:
        result = getattr(store, operation)(context=context, **values)
        if "analysis" in result:
            write_json(context.directory / "segmentation-analysis.json", result["analysis"])
        return {"status": "completed", "output": result}
    except SynthesisAnalysisError as exc:
        write_json(context.directory / "segmentation-analysis.json", exc.report)
        return {"status": "failed", "error": str(exc), "output": {"analysis": exc.report}}
    except InterruptedError:
        return {"status": "cancelled", "output": {}}


def project_generation(context, payload):
    from gen.project_generation import ProjectGenerationStore
    import cv2
    cv2.setNumThreads(2)
    store = ProjectGenerationStore(restore_project(payload["project"]))
    operation = payload["operation"]
    if operation not in {"generate", "publish"}:
        raise ValueError("프로젝트 데이터 생성 작업 종류 오류")
    values = {k: v for k, v in payload.items() if k not in {"project", "operation"}}
    try:
        return {"status": "completed", "output": getattr(store, operation)(context=context, **values)}
    except InterruptedError:
        return {"status": "cancelled", "output": {}}


def inference_archive(context, payload):
    from studio_bridge.inference import archive_inference

    if context.cancelled():
        return {"status": "cancelled"}
    result = archive_inference(restore_project(payload["project"]), payload["job"], Path(payload["job_dir"]))
    return {"status": "completed", "output": result}


def project_copy(context, payload):
    from studio_bridge.project_copy import copy_project

    return copy_project(context, payload)


def precision_benchmark(context, payload):
    from export.precision_job import precision_benchmark as compare
    return compare(context, payload)


def model_settings_job(context, payload):
    from studio_bridge.model_settings import model_settings_job as run_settings
    return run_settings(context, payload)


def alignment_job(context, payload):
    from studio_bridge.alignment import job
    return job(context, payload)


def vlm_job(context, payload):
    from studio_bridge.vlm_settings import vlm_job as run_vlm
    return run_vlm(context, payload)


def annotation_assist(context, payload):
    from studio_bridge.annotation_assist import annotation_assist as propose
    return propose(context, payload)


def gen_studio_train(context, payload):
    from studio_bridge.diffgen_page import gen_studio_train as train

    return train(context, payload)


def gen_studio_generate(context, payload):
    from studio_bridge.diffgen_page import gen_studio_generate as generate

    return generate(context, payload)


def gen_studio_manage(context, payload):
    from studio_bridge.diffgen_page import gen_studio_manage as manage

    return manage(context, payload)


def training_advice(context, payload):
    from core.training_advisor import advise
    from studio_bridge.training import OPTION_DEFAULTS, _validated, training_region_index

    project = restore_project(payload["project"])
    draft = payload.get("draft", {})
    fields = {"training_mode", "input_size", "patch_training", "patch_scale", "original_size_training",
              "class_weights", "segmentation_loss", "patchcore_crop_enabled", "patchcore_crop_width",
              "patchcore_crop_height", "model_id"}
    if not isinstance(draft, dict) or set(draft) - fields:
        raise ValueError("자동 설정에 사용할 학습 조건이 올바르지 않습니다.")
    draft = {key: _validated(value, OPTION_DEFAULTS[key], key) for key, value in draft.items()}
    for key, value in draft.items():
        setattr(project.model if key == "model_id" else project.training, key, value)
    try:
        index = training_region_index(project, context.cancelled)
    except InterruptedError:
        return {"status": "cancelled", "output": {}}
    if context.cancelled():
        return {"status": "cancelled", "output": {}}
    return {"status": "completed", "output": advise(project, index)}


def layer_view(context, payload):
    from studio_bridge.layer_view import feature_inspection
    return feature_inspection(context, payload)


def training_probe(context, payload):
    from studio_bridge.training_probe import training_probe as run
    return run(context, payload)


def experiment_evaluate(context, payload):
    from studio_bridge.experiment_eval import evaluate
    return evaluate(context, payload)


OPERATIONS = {"alignment_job": alignment_job, "layer_view": layer_view, "experiment_evaluate": experiment_evaluate, "training_probe": training_probe, "training_advice": training_advice, "gen_studio_train": gen_studio_train, "gen_studio_generate": gen_studio_generate,
              "gen_studio_manage": gen_studio_manage, "project_generation": project_generation, "seg_synthesis": seg_synthesis, "datagen_train": datagen_train, "datagen_generate": datagen_generate, "datagen_manage": datagen_manage,
              "train": train, "infer": infer, "export": export,
              "pack_train": pack_train, "pack_infer": pack_infer, "pack_export": pack_export,
              "defects": defects, "defect_publish": defect_publish, "delete_class": delete_class,
              "dataset_edit": dataset_edit, "inspect_model": inspect_model, "project_copy": project_copy,
              "precision_benchmark": precision_benchmark, "inference_archive": inference_archive,
              "model_settings_job": model_settings_job, "vlm_job": vlm_job, "annotation_assist": annotation_assist}


def run_job(request_path, monitor_parent=True):
    request_path = Path(request_path)
    context = None
    started = time.perf_counter()
    try:
        request = read_json(request_path)
        import psutil
        write_json(request_path.parent / "worker.json", {"pid": os.getpid(), "started": psutil.Process().create_time()})
        context = JobContext(request_path.parent, monitor_parent=monitor_parent,
                             parent_pid=request.get("parent_pid"), parent_started=request.get("parent_started"))
        if request["kind"] == "train":
            from core.training_journal import TrainingJournal
            try:
                context.training_journal = TrainingJournal(request["payload"]["project"], context.directory.name)
            except OSError as exc:
                context.emit("log_message", [f"프로젝트 학습 로그를 열 수 없습니다: {exc}"])
            if context.training_journal is not None:
                try:
                    from core.mlflow_tracking import ProjectTracking
                    context.mlflow = ProjectTracking(request["payload"]["project"]["filepath"])
                    context.sync_mlflow()
                except Exception as exc:
                    hint = ""
                    if isinstance(exc, ModuleNotFoundError) and not getattr(sys, "frozen", False):
                        hint = (f" 사용한 Python: {sys.executable}. "
                                "데스크톱의 모델 분석 → MLflow 열기에서 앱 실행 환경에 설치할 수 있습니다.")
                    context.emit("log_message", [f"MLflow를 연결할 수 없습니다: {exc}. 프로젝트 학습 로그에 계속 기록합니다.{hint}"])
        # 작업 프로세스에서만 모델 라이브러리를 가져오고 CPU 자원을 제한한다.
        threads = request["payload"].get("threads", max(1, min(4, os.cpu_count() or 1)))
        os.environ["OMP_NUM_THREADS"] = str(threads)
        if request["kind"] in {"layer_view", "experiment_evaluate", "train", "infer", "export", "annotation_assist", "training_probe"}:
            import torch
            torch.set_num_threads(threads)
        lock = (request_path.parent / "compute.lock" if parallel_cpu_job(request["kind"], request["payload"])
                else request_path.parent.parent / "compute.lock")
        with exclusive_file(lock):
            result = OPERATIONS[request["kind"]](context, request["payload"])
    except Exception as exc:
        traceback.print_exc()
        result = {"status": "failed", "error": str(exc)}
    finally:
        if context is not None:
            context.monitor_done.set()
    result["duration_sec"] = time.perf_counter() - started
    if context is not None and context.training_journal is not None:
        try:
            context.training_journal.finish(result, context.directory)
            context.sync_mlflow()
        except (OSError, ValueError) as exc:
            context.training_journal = None
            context.emit("log_message", [f"학습 로그 종료 결과를 저장할 수 없습니다: {exc}"])
    write_json(request_path.parent / "result.json", result)
    return result


if __name__ == "__main__":
    run_job(sys.argv[1])
