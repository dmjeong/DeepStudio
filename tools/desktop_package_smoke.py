"""배포 EXE 내부에서 GUI, 모델 로드, 독립 추론과 영구 결과 복원을 검증."""
from pathlib import Path
import os
import sys
import tempfile
import time


def _check_openvino_cpu(path):
    """Exercise the frozen OpenVINO Python bindings, ONNX frontend and CPU plugin."""
    from importlib.util import find_spec

    if getattr(sys, "frozen", False) and find_spec("openvino_telemetry") is not None:
        raise RuntimeError("설치본에 OpenVINO 텔레메트리 모듈이 포함되었습니다.")
    import numpy as np
    import openvino as ov
    from onnx import TensorProto, helper, save_model

    graph = helper.make_graph(
        [helper.make_node("Add", ["pixels", "offset"], ["prediction"])], "openvino_smoke",
        [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, [1, 1, 2, 2])],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1, 1, 2, 2])],
        [helper.make_tensor("offset", TensorProto.FLOAT, [], [2.0])],
    )
    save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    core = ov.Core()
    model = core.read_model(str(path))
    compiled = core.compile_model(model, "CPU", {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1,
                                                  "INFERENCE_NUM_THREADS": 1, "INFERENCE_PRECISION_HINT": "f32"})
    request = compiled.create_infer_request()
    request.infer({"pixels": np.ones((1, 1, 2, 2), np.float32)})
    np.testing.assert_array_equal(request.get_output_tensor(0).data, np.full((1, 1, 2, 2), 3, np.float32))
    return ov.get_version()


def _check_mlflow_ui(project_file, folder):
    """Exercise the same subprocess and readiness file used by the windowed EXE."""
    import json
    import subprocess
    from urllib.request import Request, urlopen
    from core.paths import GUI_DIR

    status_path = folder / "viewer.json"
    args = [] if getattr(sys, "frozen", False) else [str(Path(GUI_DIR) / "main.py")]
    process = subprocess.Popen([sys.executable, *args, "--mlflow-ui", str(project_file), str(status_path)])
    try:
        deadline = time.monotonic() + 90
        while not status_path.is_file():
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("MLflow 화면의 시작을 확인할 수 없습니다")
            time.sleep(.1)
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("error") or status.get("issues"):
            raise RuntimeError(str(status))
        base = status["url"].split("/#")[0]
        with urlopen(base, timeout=10) as response:
            if b"<html" not in response.read().lower():
                raise RuntimeError("MLflow 화면 파일 누락")
        request = Request(base + "/api/2.0/mlflow/experiments/get-by-name?experiment_name=DeepStudio")
        with urlopen(request, timeout=10) as response:
            if json.load(response)["experiment"]["name"] != "DeepStudio":
                raise RuntimeError("프로젝트 MLflow 실험을 찾을 수 없습니다")
    finally:
        process.kill()
        process.wait(timeout=10)


def run(output, *, require_cuda_runtime=True):
    from PySide6.QtWidgets import QApplication, QMessageBox
    from PySide6.QtCore import QTimer, Qt
    from PIL import Image
    import torch
    from models.efficientnet import EfficientNet
    from train.checkpoint import make_checkpoint_metadata
    from core.project import ProjectManager
    from core.desktop_jobs import desktop_manager, PersistentInferenceCache
    from webapp.storage import read_json, write_json
    from app.main_window import MainWindow
    from core.version import APP_VERSION
    def stage(name):
        print("SMOKE_STAGE:", name, flush=True)
    def failed_dialog(parent, title, message, *args, **kwargs):
        raise RuntimeError(f"{title}: {message}")
    QMessageBox.warning = failed_dialog
    QMessageBox.critical = failed_dialog
    stage("imports_ready")
    import importlib
    from core.paths import PYTHON_DIR
    runtime_modules = (
        "timm", "scipy", "safetensors", "onnxruntime.transformers.float16",
        "dataset.loaders", "models.model_dependencies", "models.segmentation_models",
        "models.modern_segmentation", "models.cracksegnet", "models.eomt", "models.dinomaly",
        "models.dinov2_segmentation", "runtime.dense_deployment", "runtime.onnx_session",
        "export.quantize_dense", "export.export_fp16_onnx", "export.benchmark_fp16", "export.benchmark_ramp",
        "export.classification_ramp", "export.ramp_blocks", "export.segmentation_mixed_precision",
        "export.precision_report", "export.precision_profile", "gen.project_generation",
        "widgets.project_generation_widget", "vlm.comparison",
    )
    for module in runtime_modules:
        importlib.import_module(module)
    # Separate Python processes execute these by path even when the GUI is frozen.
    for script in ("runner.py", "setup_runtime.py", "intel_probe.py"):
        path = Path(PYTHON_DIR) / "vlm" / script
        if not path.is_file():
            raise FileNotFoundError(path)
    stage("model_and_generation_imports_ready")
    if require_cuda_runtime:
        if not torch.version.cuda:
            raise RuntimeError("GPU 지원 배포에 CPU 전용 PyTorch 포함됨")
        library = Path(torch.__file__).parent / "lib"
        for name in ("torch_cuda.dll", "c10_cuda.dll"):
            if not (library / name).is_file():
                raise RuntimeError(f"배포 CUDA DLL 누락: {name}")
        stage("cuda_runtime_bundled")
    import torchvision
    kept = torchvision.ops.nms(torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.]]),
                               torch.tensor([.9, .8]), .5)
    if kept.tolist() != [0]:
        raise RuntimeError("패키지의 torchvision NMS 연산 검증 실패")
    stage("native_nms_ready")
    torch.set_num_threads(1)
    app = QApplication.instance() or QApplication([])
    os.environ["DEEP_STUDIO_DESKTOP_STATE_DIR"] = str(Path(output).parent / "smoke-state")
    window = MainWindow()
    stage("window_ready")
    ticks = []
    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start()
    def wait(predicate, limit=150):
        deadline = time.monotonic() + limit
        while predicate():
            app.processEvents()
            if time.monotonic() > deadline:
                raise TimeoutError("패키지 작업 완료 시간 초과")
            time.sleep(.01)
        app.processEvents()
    with tempfile.TemporaryDirectory(prefix="studio-smoke-") as folder:
        root = Path(folder)
        frozen = bool(getattr(sys, "frozen", False))
        openvino_version = None
        if sys.platform == "win32" or not frozen:
            openvino_version = _check_openvino_cpu(root / "openvino.onnx")
            stage("openvino_cpu_ready")
        project = ProjectManager.create_new("검증 프로젝트", "classify", str(root / "project"), ["OK", "NG"])
        ProjectManager.save(project)
        _check_mlflow_ui(ProjectManager.get_active_filepath(project), root)
        stage("mlflow_tracking_ui_ready")
        window.set_project(project)
        window.show()
        wait(lambda: getattr(window.dataset_page, "_scan_worker", None) is not None)
        stage("dataset_ready")
        weights = root / "fixture.pt"
        model = EfficientNet(num_classes=2, in_channels=1).eval()
        checkpoint = make_checkpoint_metadata("classify", 2, ["OK", "NG"], (64, 64), 1)
        checkpoint.update(engine="efficientnet", model_config=model.checkpoint_config(), model_state_dict=model.state_dict())
        torch.save(checkpoint, weights)
        image_path = root / "image.png"
        Image.new("RGB", (96, 64), (170, 80, 20)).save(image_path)
        page = window.inference_page
        window.content_stack.setCurrentWidget(page)
        page.ckpt_edit.setText(str(weights))
        before = len(ticks)
        stage("model_inspection_start")
        page._start_model_inspection()
        wait(lambda: page._model_inspection is not None)
        if not page._process_model:
            raise RuntimeError(page.model_info.text())
        stage("model_inspection_ready")
        page._batch_images = [str(image_path)]
        page._current_image = str(image_path)
        page.gradcam_checkbox.setChecked(True)
        stage("inference_start")
        page._run_inference()
        wait(lambda: page._inference_worker is not None)
        stage("inference_ready")
        result = page._inference_results[str(image_path)]
        if result.status == "error" or result.inference_sec is None:
            raise RuntimeError(str(result))
        if len(ticks) - before < 3:
            raise RuntimeError("GUI 이벤트 루프 응답 없음")
        job = next(j for j in desktop_manager().list(limit=100) if j["kind"] == "infer")
        saved = read_json(desktop_manager().directory(job["id"]) / "results/0.json")
        restored = PersistentInferenceCache(desktop_manager().directory(job["id"]))
        if restored.get(str(image_path)) is None or not saved["cache_ready"]:
            raise RuntimeError("영구 결과 복원 실패")
        page._restore_inference_job(job["id"])
        stage("defect_preview_start")
        normal = Path(project.data.train_dir) / "OK" / "normal.png"
        Image.new("RGB", (96, 64), (128, 128, 128)).save(normal)
        generation_page = window.defect_gen_page
        window.content_stack.setCurrentWidget(generation_page)
        generation_page.show_legacy()
        defect = generation_page.legacy
        defect._start_generation(preview=True)
        wait(lambda: defect._worker is not None)
        if not defect._job_result or defect._job_result["status"] != "completed" or defect.result_list.count() != 1:
            raise RuntimeError("배포 EXE 합성 후보 생성 실패: " + defect.progress_label.text())
        defect.result_list.item(0).setCheckState(Qt.CheckState.Checked)
        defect._publish()
        wait(lambda: defect._worker is not None)
        if defect._job_result["status"] != "completed" or defect._job_result["output"].get("saved") != 1:
            raise RuntimeError("배포 EXE 합성 검수 저장 실패: " + defect.progress_label.text())
        stage("defect_review_saved")
        stage("project_class_generation_start")
        custom = generation_page.project_generation
        generation_page.tabs.setCurrentWidget(custom)
        custom.classes.item(1, 0).setCheckState(Qt.CheckState.Checked)
        custom.classes.cellWidget(1, 2).setValue(1)
        custom.generate()
        wait(lambda: custom._worker is not None)
        if custom._result["status"] != "completed" or custom.samples.count() != 1:
            raise RuntimeError("배포 EXE 프로젝트 클래스 생성 실패: " + custom.message.text())
        custom.samples.item(0).setCheckState(Qt.CheckState.Checked)
        custom.publish()
        wait(lambda: custom._worker is not None)
        if custom._result["status"] != "completed" or not Path(custom.output_path).is_file():
            raise RuntimeError("배포 EXE 생성 프로젝트 저장 실패: " + custom.message.text())
        generated_project = ProjectManager.load(custom.output_path)
        if not list((Path(generated_project.data.train_dir) / "NG").glob("generated-*.png")):
            raise RuntimeError("배포 EXE 클래스 폴더 또는 생성 이미지 누락")
        stage("project_class_generation_saved")
        wait(lambda: getattr(window.dataset_page, "_scan_worker", None) is not None)
        screenshot = Path(output).with_suffix(".png")
        window.grab().save(str(screenshot))
        write_json(output, {"version": APP_VERSION, "frozen": frozen,
            "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "openvino_cpu_version": openvino_version,
            "gui_ticks": len(ticks) - before, "inference_status": result.status,
            "gradcam_status": result.gradcam_status, "persistent_results": True, "defect_review_saved": True,
            "mlflow_tracking_ui": True, "runtime_modules": list(runtime_modules), "project_class_generation_saved": True})
        desktop_manager().close()
        window.project = None  # 종료 확인 대화상자는 자동 배포 검증에서 생략
        window.close()
    timer.stop()
    from PySide6.QtCore import QCoreApplication, QEvent
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
