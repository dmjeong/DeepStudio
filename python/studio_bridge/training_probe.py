"""Run a single optimizer update in the disposable desktop job process."""
from pathlib import Path
from tempfile import TemporaryDirectory


class _UpdateComplete(BaseException):
    """Stop at the first real optimizer update even for adapters handling Exception."""


def device_inventory():
    import torch
    from core.accelerator import nvidia_devices
    inventory = []
    drivers = nvidia_devices()
    for index in range(torch.cuda.device_count()):
        try:
            free, total = torch.cuda.mem_get_info(index)
            inventory.append(dict(id=f"cuda:{index}", name=torch.cuda.get_device_name(index),
                                  free_mib=free // 1048576, total_mib=total // 1048576))
        except RuntimeError as error:
            inventory.append(dict(id=f"cuda:{index}", name="장치 조회 실패", error=str(error)))
    return dict(devices=inventory, drivers=drivers, torch=str(torch.__version__), cuda=torch.version.cuda)


def training_probe(context, payload):
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook
    from core.accelerator import runtime_report
    from core.device_manager import get_device_manager
    from core.training_modes import validate_training_options
    from webapp.storage import restore_project
    from webapp.worker import _train_builtin_project, _train_sam2_project, _train_upstream_project

    project = restore_project(payload["project"])
    cfg = project.training
    caps = validate_training_options(project)
    target = get_device_manager().get_device(cfg.device)
    hardware = runtime_report(str(target), check=True)
    if hardware.get("error"):
        raise RuntimeError(hardware["error"])
    result = dict(device=str(target), model_id=project.model.model_id, name=hardware["name"],
                  requested_batch=cfg.batch_size, optimizer_step=False, **device_inventory())
    cuda = target.type == "cuda"
    if cuda:
        torch.cuda.synchronize(target)
        torch.cuda.empty_cache()
        result["free_mib"] = torch.cuda.mem_get_info(target)[0] // 1048576
        torch.cuda.reset_peak_memory_stats(target)
    if project.task == "anomaly" and cfg.anomaly_method == "patchcore" and caps["engine"] != "dinomaly":
        result["note"] = "PatchCore는 옵티마이저 없이 특징을 수집합니다. 장치만 검사했고 메모리 뱅크 용량은 확인하지 않았습니다."
        return dict(status="completed", output=result)
    from .training import training_asset_id
    from .weights import prepare_weight
    asset = training_asset_id(project, cfg.training_mode)
    if asset and prepare_weight(context, asset) is None:
        return dict(status="cancelled", output=result)

    def after_update(optimizer, args, kwargs):
        if not any(p.grad is not None and p.device == target for g in optimizer.param_groups for p in g["params"]):
            raise RuntimeError("선택 장치에서 기울기가 있는 파라미터를 찾지 못했습니다.")
        if cuda:
            torch.cuda.synchronize(target)
        result["optimizer_step"] = True
        raise _UpdateComplete()

    # Keep dataset and initial checkpoint paths read-only. Any generated crops,
    # logs, models and fallback writes belong to the probe, never the project.
    with TemporaryDirectory(dir=context.directory, prefix="probe-") as directory:
        project.project_dir = directory
        project._active_filepath = str(Path(directory) / "probe.dvproj")
        project.runs.clear()
        handle = register_optimizer_step_post_hook(after_update)
        try:
            if caps["engine"] in ("builtin", "dinomaly"):
                _train_builtin_project(context, project, target, class_report=True)
            elif caps["engine"] == "sam2":
                _train_sam2_project(context, project, target)
            elif caps["engine"] == "upstream":
                _train_upstream_project(context, project, target)
            else:
                from core.training_engine import TrainingEvents
                from core.efficientnet_trainer import EfficientNetTrainWorker
                from core.trainer import TrainWorker
                worker = EfficientNetTrainWorker if caps["engine"] == "efficientnet" else TrainWorker
                worker(project, signals=TrainingEvents(context.emit), should_stop=context.cancelled).run()
            if context.cancelled():
                return dict(status="cancelled", output=result)
            raise RuntimeError(context.failure or "검사에서 실제 파라미터 갱신을 확인하지 못했습니다.")
        except _UpdateComplete:
            result["note"] = "첫 파라미터 갱신 완료. 검증·저장·다른 입력 크기에서는 메모리가 더 필요할 수 있습니다."
        except torch.cuda.OutOfMemoryError as exc:
            result["note"] = f"메모리 부족. 배치를 {max(1, cfg.batch_size // 2)}로 낮추거나 AMP 또는 패치를 선택하고 다시 확인하세요."
            if cfg.batch_size == 1:
                result["note"] = "배치 1에서도 메모리가 부족합니다. AMP·패치·모델 크기를 확인하세요."
            result["oom"] = True
        finally:
            handle.remove()
        if cuda:
            result.update(peak_mib=torch.cuda.max_memory_allocated(target) // 1048576,
                          reserved_mib=torch.cuda.max_memory_reserved(target) // 1048576)
            if result["reserved_mib"] >= result["free_mib"] * .85 and cfg.batch_size > 1:
                result["suggested_batch"] = max(1, cfg.batch_size // 2)
    return dict(status="completed", output=result)
