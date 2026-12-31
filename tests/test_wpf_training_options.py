"""Check the WPF training form against real registry and worker paths."""

from copy import deepcopy
from pathlib import Path

from PIL import Image
import pytest

from webapp.jobs import JobManager
from webapp.storage import project_view, read_json
from core.project import ProjectManager
from studio_bridge.training import apply_training_options, training_options


def project(tmp_path, task):
    value = ProjectManager.create_new("dataset", task, str(tmp_path / task), ["normal", "defect"])
    ProjectManager.save(value)
    return value


@pytest.mark.parametrize(("task", "model", "mode", "count"), [
    ("classify", "efficientnet_b1", "efficientnet_scratch", 11),
    ("detect", "re_detr_v4_medium", "upstream_scratch", 6),
    ("segment", "unet_lite", "builtin_scratch", 25),
    ("anomaly", "patchcore_resnet18", "custom", 3),
])
def test_all_task_model_choices(tmp_path, task, model, mode, count):
    current = project(tmp_path, task)
    options = training_options(current, model)
    assert options["runnable"] and len(options["models"]) >= count
    assert options["model_id"] == model
    assert options["defaults"]["model_id"] == model
    assert mode in {row["id"] for row in options["modes"]}
    if model == "unet_lite":
        assert options["defaults"]["training_mode"] == "builtin_scratch"
        assert all(row["pretrained_asset"] is None for row in options["modes"])
    elif task == "classify":
        assert options["defaults"]["efficientnet_model"] == model
        assert options["defaults"]["input_size"] == 240
    elif task == "detect":
        assert options["input_channels"] == (3,) and options["defaults"]["input_size"] == 640
        assert "" in {row["model_id"] for row in options["models"]}
    elif task == "anomaly":
        assert options["defaults"]["patchcore_backbone"] == "resnet18"
        assert options["modes"][0]["pretrained_asset"]["id"] == "resnet18"


def test_model_mode_and_input_constraints(tmp_path):
    current = project(tmp_path, "segment")
    dino = training_options(current, "dinov3_vitb16_seg")
    transfer = next(row for row in dino["modes"] if row["id"] == "builtin_transfer")
    assert transfer["requires_checkpoint"] and ".safetensors" in transfer["checkpoint_extensions"]
    sam = training_options(current, "sam2_hiera_tiny")
    assert {mode["id"] for mode in sam["modes"]} == {"sam2_finetune", "sam2_transfer"}
    assert all(not mode["capabilities"]["patch_training"] for mode in sam["modes"])
    with pytest.raises(ValueError, match="학습 모드"):
        apply_training_options(current, {"model_id": "unet_lite", "training_mode": "builtin_finetune"})
    with pytest.raises(ValueError, match="패치 학습"):
        apply_training_options(current, {"model_id": "unet_lite", "training_mode": "builtin_scratch",
                                         "patch_training": True, "original_size_training": True})
    with pytest.raises(ValueError, match="태스크"):
        apply_training_options(current, {"model_id": "resnet18", "training_mode": "builtin_scratch"})
    disabled = training_options(project(tmp_path, "obb"))
    assert not disabled["runnable"] and not disabled["modes"]


def test_patchcore_single_fit_profile_matches_worker_and_preserves_other_engines(tmp_path):
    current = project(tmp_path, "anomaly")
    current.training.epochs = 18
    current.training.use_amp = True
    for model_id in (current.model.model_id, ""):  # Legacy projects can have no model ID.
        current.model.model_id = model_id
        profile = training_options(current)
        assert profile["modes"][0]["capabilities"]["patchcore"]
        assert profile["defaults"]["epochs"] == 1 and not profile["defaults"]["use_amp"]
        assert current.training.epochs == 18 and current.training.use_amp
        submitted = deepcopy(current)
        apply_training_options(submitted, {"epochs": 18, "use_amp": True})
        assert submitted.training.epochs == 1 and not submitted.training.use_amp

    current.model.model_id = "patchcore_resnet18"
    current.training.anomaly_method = "reconstruction"
    for model_id in (current.model.model_id, "dinomaly_vits14"):
        profile = training_options(current, model_id)
        assert not profile["modes"][0]["capabilities"]["patchcore"]
        assert profile["defaults"]["epochs"] == 18 and profile["defaults"]["use_amp"]


def test_patchcore_source_changes_do_not_reuse_incompatible_weights(tmp_path):
    current = project(tmp_path, "anomaly")
    weights = tmp_path / "bank.pt"
    weights.touch()
    apply_training_options(current, {"patchcore_weight_source": "patchcore",
                                     "patchcore_weights": str(weights), "patchcore_append": True})
    assert training_options(current)["defaults"]["patchcore_append"]
    other = training_options(current, "patchcore_resnet18")["defaults"]
    assert not other["patchcore_weights"] and not other["patchcore_append"]
    with pytest.raises(ValueError, match="가중치"):
        apply_training_options(deepcopy(current), {"model_id": "patchcore_resnet18"})
    weights.unlink()
    apply_training_options(current, {"patchcore_weight_source": "imagenet"})
    assert current.training.patchcore_weights == "" and not current.training.patchcore_append


@pytest.mark.parametrize(("options", "message"), [
    ({"patchcore_weight_source": "backbone"}, "가중치"),
    ({"patchcore_weight_source": "unknown"}, "가중치"),
    ({"patchcore_append": True}, "추가"),
    ({"patchcore_sampling_ratio": 1.1}, "비율"),
    ({"patchcore_seed": -1}, "시드"),
    ({"patchcore_augmentation_views": 11}, "증강"),
    ({"patchcore_augmentation_views": 1, "augmentation": {"horizontal_flip": 1.2}}, "증강"),
    ({"patchcore_crop_enabled": True, "patchcore_crop_width": 65537}, "중앙 크롭"),
])
def test_invalid_patchcore_options_rejected_before_weight_download(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        apply_training_options(project(tmp_path, "anomaly"), options)


def test_fixed_input_sizes_match_native_workers(tmp_path):
    from core.model_registry import ModelRegistry
    from core.training_modes import SAM2_ADAPTER_IDS
    from models.upstream_models import UPSTREAM_MODELS

    sizes = {key: spec.input_size for key, spec in UPSTREAM_MODELS.items()}
    sizes.update(dict.fromkeys(SAM2_ADAPTER_IDS, 1024))
    projects = {task: project(tmp_path, task) for task in ("segment", "classify", "detect", "anomaly")}
    for spec in ModelRegistry.builtin().list(surface="desktop"):
        current = deepcopy(projects[spec.task])
        profile = training_options(current, spec.model_id)
        expected = sizes.get(spec.model_id)
        assert profile["constraints"]["fixed_input_size"] == expected, spec.model_id
        if expected is None:
            continue
        assert profile["defaults"]["input_size"] == expected
        options = {"model_id": spec.model_id, "training_mode": profile["defaults"]["training_mode"],
                   "input_size": 64}
        with pytest.raises(ValueError, match=f"{expected}"):
            apply_training_options(deepcopy(current), options)
        if spec.model_id in UPSTREAM_MODELS:
            with pytest.raises(ValueError, match=f"{expected}"):
                apply_training_options(deepcopy(current), {**options, "patch_training": True})
        apply_training_options(current, {**options, "original_size_training": True})
        assert current.training.original_size_training and current.training.input_size == 64


def test_old_detector_size_and_patch_settings_do_not_block_full_frame_training(tmp_path):
    current = project(tmp_path, "detect")
    current.training.input_size = 416
    current.training.patch_training = True
    current.training.patches_per_image = 4
    current.training.small_object_coverage = True

    profile = training_options(current)
    assert profile["defaults"]["input_size"] == 640
    assert current.training.input_size == 416
    apply_training_options(current, {"patch_training": False})
    assert current.training.input_size == 640
    assert not current.training.small_object_coverage
    assert current.training.patches_per_image == 4
    with pytest.raises(ValueError, match="패치"):
        apply_training_options(current, {"small_object_coverage": True})


@pytest.mark.parametrize("original", [False, True])
def test_sam2_requires_explicitly_disabling_a_saved_segment_crop(tmp_path, original):
    from core.training_modes import SAM2_ADAPTER_IDS
    from dataset.center_crop import configured_center_crop

    current = project(tmp_path, "segment")
    current.training.patchcore_crop_enabled = True
    current.training.patchcore_crop_width = 70
    current.training.patchcore_crop_height = 45
    current.training.original_size_training = original
    saved = ProjectManager.save(current)
    for model_id in SAM2_ADAPTER_IDS:
        defaults = training_options(current, model_id)["defaults"]
        assert defaults["patchcore_crop_enabled"]
        assert (defaults["patchcore_crop_width"], defaults["patchcore_crop_height"]) == (70, 45)
        options = {"model_id": model_id, "training_mode": "sam2_finetune"}
        with pytest.raises(ValueError, match="중앙 크롭"):
            apply_training_options(deepcopy(current), options)
        updated = ProjectManager.load(saved)
        apply_training_options(updated, {**options, "patchcore_crop_enabled": False})
        assert configured_center_crop(updated.training) is None
        assert updated.training.original_size_training is original
        assert (updated.training.patchcore_crop_width, updated.training.patchcore_crop_height) == (70, 45)
    assert configured_center_crop(ProjectManager.load(saved).training) == {"width": 70, "height": 45}


def test_segmentation_crop_matches_worker_dimensions(tmp_path):
    from dataset.center_crop import configured_center_crop

    current = project(tmp_path, "segment")
    options = {"model_id": "unet_lite", "training_mode": "builtin_scratch",
               "patchcore_crop_enabled": True, "patchcore_crop_width": 70, "patchcore_crop_height": 45}
    apply_training_options(current, options)
    assert configured_center_crop(current.training) == {"width": 70, "height": 45}
    with pytest.raises(ValueError, match="중앙 크롭"):
        apply_training_options(deepcopy(current), {**options, "patchcore_crop_width": 65537})


def test_existing_project_training_choices_preserved(tmp_path):
    current = project(tmp_path, "classify")
    current.model.model_id = ""
    current.training.training_mode = "custom"
    current.training.optimizer = "sgd"
    current.training.use_amp = False
    current.training.device = "cuda:1"
    ProjectManager.save(current)
    saved = Path(ProjectManager.get_active_filepath(current)).read_bytes()
    defaults = training_options(current)["defaults"]
    assert (defaults["training_mode"], defaults["optimizer"], defaults["device"], defaults["use_amp"]) == (
        "custom", "sgd", "cuda:1", False,
    )
    apply_training_options(current, {"epochs": 5})
    assert current.training.training_mode == "custom" and current.training.optimizer == "sgd"
    assert Path(ProjectManager.get_active_filepath(current)).read_bytes() == saved


def test_classification_options_drive_actual_scratch_worker(tmp_path):
    current = project(tmp_path, "classify")
    for split in ("train", "val"):
        for index, label in enumerate(current.data.class_names):
            folder = Path(getattr(current.data, f"{split}_dir")) / label
            for image_id in range(2):
                Image.new("RGB", (40, 40), (25 + index * 195, 20 + image_id * 15, 60)).save(folder / f"{image_id}.png")
    apply_training_options(current, {
        "model_id": "resnet18", "training_mode": "builtin_scratch", "device": "cpu",
        "epochs": 1, "batch_size": 4, "input_size": 32, "in_channels": 3, "use_amp": False,
        "augmentation": {"rotation": 0, "horizontal_flip": 0},
    })
    assert current.training.augmentation.rotation == 0.0 and current.training.augmentation.color_jitter == 0.2
    jobs = JobManager(tmp_path / "state")
    job = jobs.start("train", {"project": project_view(current), "project_digest": current._saved_digest,
                               "threads": 1, "class_report": True, "persist_project": False})
    try:
        jobs.monitor.join(timeout=90)
        assert not jobs.monitor.is_alive()
        result = jobs.read(job["id"])
        assert result["job"]["status"] == "completed", result["console"]
        run = result["job"]["output"]["runs"][0]
        assert run["best_epoch"] == 1 and Path(run["checkpoint_path"]).is_file()
        report = read_json(jobs.directory(job["id"]) / "project_result.json")
        assert report["runs"][0]["config_snapshot"]["requested_config"]["model"]["model_id"] == "resnet18"
        assert any(event["event"] == "epoch_finished" for event in result["events"])
    finally:
        jobs.close()


def test_every_built_in_model_has_a_native_training_profile(tmp_path):
    from core.model_registry import ModelRegistry

    models = ModelRegistry.builtin().list(surface="desktop")
    from models.vmamba_catalog import MODELS
    assert len(models) == 60
    assert set(MODELS) <= {spec.model_id for spec in models}
    projects = {task: project(tmp_path, task) for task in {spec.task for spec in models}}
    for spec in models:
        current = projects[spec.task]
        profile = training_options(current, spec.model_id)
        assert profile["runnable"] and profile["modes"], spec.model_id
        assert profile["defaults"]["model_id"] == spec.model_id
        assert profile["defaults"]["in_channels"] in spec.input_channels
        assert profile["defaults"]["training_mode"] in {mode["id"] for mode in profile["modes"]}
        assert set(profile["input_channels"]) == set(spec.input_channels)
        assert {"infer", "export_onnx", "cpp", "csharp"} <= set(spec.capabilities), spec.model_id


@pytest.mark.parametrize(("task", "model", "expected"), [
    ("classify", "efficientnet_b1", ["accuracy", "f1_macro", "recall_macro", "val_loss"]),
    ("classify", "libreyolo_classify_mobilenetv4_small", []),
    ("detect", "", ["mAP_50_95", "mAP_50", "val_loss"]),
    ("detect", "re_detr_v4_medium", ["mAP_50_95"]),
    ("segment", "unet_lite", ["mIoU", "dice_score", "val_loss"]),
    ("segment", "sam2_hiera_tiny", []),
    ("anomaly", "patchcore_resnet18", []),
    ("anomaly", "dinomaly_vits14", ["val_loss"]),
])
def test_best_choices_by_engine(tmp_path, task, model, expected):
    form = training_options(project(tmp_path, task), model)
    for mode in form["modes"]:
        choices = mode["capabilities"]["best_choices"]
        assert [item["id"] for item in choices] == ["engine_default", *expected]
        assert all(item["label"] and item["description"] for item in choices)


def test_best_metric_model_switch_and_explicit_invalid_value(tmp_path):
    current = project(tmp_path, "detect")
    current.training.selection_metric = "mAP_50"
    assert training_options(current, "re_detr_v4_medium")["defaults"]["selection_metric"] == "engine_default"
    assert current.training.selection_metric == "mAP_50"
    with pytest.raises(ValueError, match="Best"):
        apply_training_options(current, {"model_id": "re_detr_v4_medium",
            "training_mode": "upstream_scratch", "selection_metric": "val_loss"})


def test_native_dice_selection_reaches_worker(tmp_path):
    from tests.test_studio_bridge import connection, wait_for_job
    from tests.test_wpf_experiments import _images
    current = project(tmp_path, "segment")
    _images(Path(current.data.root))
    with connection(tmp_path / "state") as call:
        job = call("start", {"kind": "train", "project_path": current._active_filepath, "threads": 1,
            "options": {"model_id": "unet_lite", "training_mode": "builtin_scratch",
                        "device": "cpu", "epochs": 1, "batch_size": 2, "input_size": 48,
                        "selection_metric": "dice_score", "use_amp": False}})
        finished, _ = wait_for_job(call, job["id"])
        assert finished["job"]["status"] == "completed", finished.get("console", finished["job"])
        run = finished["job"]["output"]["runs"][0]
        assert run["best_metric_name"] == "dice_score"
        assert run["best_metric"] == pytest.approx(run["metrics_history"]["dice_score"][0])


def test_resolution_risk_ignores_holdouts_and_measures_active_crop(tmp_path):
    import numpy as np
    from tests.test_studio_bridge import connection, wait_for_job
    current = project(tmp_path, "segment")
    root = Path(current.data.root)
    mask = np.zeros((192, 256), np.uint8)
    mask[40, 40:130] = 1
    mask[80:96, 116:140] = 1
    for split in ("train", "val", "test"):
        Image.new("L", (256, 192), 55).save(root / "images" / split / "chip.png")
        Image.fromarray(mask).save(root / "masks" / split / "chip.png")
    with connection(tmp_path / "state") as call:
        def inspect(**updates):
            draft = {"model_id": "unet_lite", "training_mode": "builtin_scratch",
                     "input_size": 64, "patch_training": False, "original_size_training": False, **updates}
            job = call("start", {"kind": "training_advice", "project_path": current._active_filepath, "draft": draft})
            finished, _ = wait_for_job(call, job["id"])
            assert finished["job"]["status"] == "completed", finished["job"].get("error")
            return finished["job"]["output"]["risk"]
        resized = inspect()
        assert resized["regions"] == 2 and resized["lost"] == 1
        cropped = inspect(patchcore_crop_enabled=True, patchcore_crop_width=64, patchcore_crop_height=64)
        assert cropped["regions"] == 1 and cropped["lost"] == 0
        assert inspect(patch_training=True, patch_scale=0.25)["lost"] == 1
        assert inspect(patch_training=True, patch_scale=1.0)["lost"] == 0
        assert inspect(original_size_training=True)["lost"] == 0


def test_normalization_mode_is_scoped_to_builtin_segmentation(tmp_path):
    current = project(tmp_path, "segment")
    opts = {"model_id": "unet_lite", "training_mode": "builtin_scratch", "normalization_mode": "train"}
    apply_training_options(current, opts)
    assert training_options(current)["defaults"]["normalization_mode"] == "train"
    dino = training_options(current, "dinov2_vitb14_reg_seg")
    assert all(item["capabilities"]["domain_normalization"] for item in dino["modes"])
    sam = training_options(current, "sam2_hiera_tiny")
    assert sam["defaults"]["normalization_mode"] == "imagenet"
    assert not any(item["capabilities"]["domain_normalization"] for item in sam["modes"])
    with pytest.raises(ValueError, match="정규화"):
        apply_training_options(current, dict(opts, normalization_mode="test"))
    with pytest.raises(ValueError, match="정규화"):
        apply_training_options(project(tmp_path, "classify"),
                               {"model_id": "efficientnet_b0", "training_mode": "efficientnet_scratch",
                                "normalization_mode": "train"})
