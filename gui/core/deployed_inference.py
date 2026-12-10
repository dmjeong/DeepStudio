"""Use the same deployment inputs and decoding as the precision comparison."""

from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from core.inference_region import resolve_input_region
from core.inference_types import InferenceResult, make_anomaly_result
from core.spatial_preview import draw_detection_boxes, segmentation_labels, segmentation_preview


class DeployedInference:
    def __init__(self, source, *, key_path=None, runtime="auto", threads=4, input_region=None):
        from export.model_crypto import load_package, model_names, read_key
        from export.precision_benchmark import _Runner

        source = Path(source)
        graphs = None
        if source.suffix.lower() == ".dvsenc":
            if not key_path:
                raise ValueError("암호화 모델의 .key 파일을 선택하세요.")
            config, graphs = load_package(source, read_key(key_path))
        else:
            manifest = source.with_suffix(".json") if source.suffix.lower() == ".onnx" else source
            config = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("ONNX 배포 설정을 선택하세요.")
            for name in model_names(config):
                dependency = (source.parent / name).resolve(strict=True)
                if not dependency.is_file() or not dependency.is_relative_to(source.parent.resolve()):
                    raise ValueError("ONNX 그래프가 배포 폴더 밖에 있습니다.")
            if source.suffix.lower() == ".onnx" and (source.parent / config["model_path"]).resolve() != source.resolve():
                raise ValueError("선택한 ONNX와 배포 JSON이 가리키는 모델이 다릅니다.")
        if not config.get("cpp_supported") or config.get("task") not in {"classify", "detect", "segment", "anomaly"}:
            raise ValueError("Studio 배포 설정과 ONNX 그래프가 필요합니다.")
        cfg = self.config = deepcopy(config)
        saved = cfg["preprocessing"].get("center_crop")
        self.input_region = resolve_input_region(input_region, saved, (cfg["input_height"], cfg["input_width"]))
        if cfg["preprocessing"].get("whole_image") and self.input_region["center_crop"] != saved:
            raise ValueError("고정된 전체 판정 영역 모델은 내보낼 때 저장된 영역을 사용하세요.")
        cfg["preprocessing"]["center_crop"] = self.input_region["center_crop"]
        self.runner = _Runner(source, cfg, threads, runtime if runtime in {"onnxruntime", "openvino"} else "onnxruntime",
                              graph_data=graphs)
        self.info = self.runner.detail
        self.runtime_warning = "SAM2 배포 검사는 중앙 양성점 기준입니다." if cfg["backend"] == "sam2" else ""
        self._evaluation_project = self._heatmap_cache = self._gradcam = self._current_preview_rgb = None
        self._original_preview_rgb = self._current_label_map = None

    def infer(self, image_path):
        from dataclasses import replace
        import cv2
        from core.image_display import display_rgb
        from core.segmentation_evaluation import evaluate_segmentation
        from dataset.center_crop import center_crop_box, restore_detections
        from export.precision_benchmark import _read_image

        now = perf_counter()
        self._current_preview_rgb = self._original_preview_rgb = self._current_label_map = None
        try:
            pixels = _read_image(Path(image_path))
            if pixels.ndim == 3:
                mode = cv2.COLOR_BGR2RGB if pixels.shape[2] == 3 else cv2.COLOR_BGRA2RGB
                original = display_rgb(cv2.cvtColor(pixels, mode))
            else:
                original = display_rgb(pixels)
            self._current_preview_rgb = self._original_preview_rgb = original
            cfg = self.config
            task = cfg["task"]
            before = self.runner.model_seconds
            prediction = self.runner.predict(Path(image_path), decoded=pixels, defects=task == "segment")
            model_seconds = self.runner.model_seconds - before
            details = {"class_names": cfg.get("class_names", [])}
            if task == "classify":
                top, probabilities = prediction
                details["probabilities"] = probabilities.tolist()
                result = InferenceResult(image_path, "ok", task, details["class_names"][top], details=details)
            elif task == "detect":
                detections = prediction
                if self.input_region["center_crop"]:
                    detections = restore_detections(detections, original.shape[1::-1], self.input_region["center_crop"])
                self._current_preview_rgb = draw_detection_boxes(original, detections)
                details["detections"] = detections
                result = InferenceResult(image_path, "ok", task, f"{len(detections)}개 탐지", details=details)
            elif task == "segment":
                from core.segment_defects import judge, summary_text

                mask, defects = prediction
                if cfg["backend"] == "sam2":
                    from core.sam2_automatic import mask_class_names

                    details["class_names"] = mask_class_names(cfg.get("foreground_label"))
                details.update(defects)
                x, y, right, bottom = center_crop_box(original.shape[1::-1], self.input_region["center_crop"])
                region = original[y:bottom, x:right]
                labels = segmentation_labels(mask, region.shape[1], region.shape[0])
                num_classes = 2 if cfg["backend"] == "sam2" else cfg["num_classes"]
                painted, counts = segmentation_preview(mask, region, num_classes, class_names=details["class_names"],
                                                        details_out=details, labels=labels)
                overlay = original.copy()
                overlay[y:bottom, x:right] = painted
                self._current_preview_rgb = overlay
                self._current_label_map = np.zeros(original.shape[:2], dtype=labels.dtype)
                self._current_label_map[y:bottom, x:right] = labels
                for row in details["segmentation_regions"]:
                    a, b, c, d = row["bbox"]
                    row["bbox"] = [a + x, b + y, c + x, d + y]
                details["pixel_counts"] = counts
                details["segmentation_evaluation"] = evaluate_segmentation(
                    mask, image_path, original.shape, details["class_names"], self._evaluation_project,
                    crop_box=[x, y, right, bottom] if self.input_region["center_crop"] else None,
                    capture_target=getattr(self, "_capture_ground_truth", None))
                verdict = judge(details)
                result = InferenceResult(image_path, "ok", task, summary_text(verdict), details=details)
            else:
                threshold = cfg.get("postprocessing", {}).get("threshold")
                result = make_anomaly_result(image_path, prediction, threshold)
            return replace(result, elapsed_sec=perf_counter() - now, inference_sec=model_seconds, inference_status="ok")
        except (ValueError, RuntimeError, OSError, IndexError, KeyError) as exc:
            return InferenceResult(image_path, "error", self.config["task"], "ERROR", error=str(exc),
                                   elapsed_sec=perf_counter() - now, inference_status="failed")
