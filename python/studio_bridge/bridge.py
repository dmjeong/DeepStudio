"""Headless WPF service. Frame payloads are UTF-8 JSON objects.

The existing JobManager owns job state and the worker owns model operations.
A start receipt is written before launching anything so a disconnected client
can retransmit the same request ID without running the operation twice.
"""

from __future__ import annotations

from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import traceback
import uuid

from model_runtime.worker_protocol import Frame, WorkerProtocolError, response_request_id
from webapp.jobs import JobManager, TERMINAL
from webapp.locking import exclusive_file
from webapp.storage import digest, json_value, project_view, read_json, restore_project, write_json
from webapp.worker import OPERATIONS
from core.project import ProjectManager
from core.version import APP_VERSION


PROTOCOL_VERSION = 1
CANCEL_TIMEOUT = 30

class BridgeError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _object(data):
    if not isinstance(data, dict):
        raise ValueError("JSON 객체를 지정하세요.")
    return data


def _path(value, label, suffix=None):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"{label}의 절대 경로를 지정하세요.")
    path = Path(value)
    if suffix and path.suffix.lower() != suffix:
        raise ValueError(f"{label} 확장자는 {suffix}여야 합니다.")
    # Canonicalize cross-process project identities, including existing links.
    return str(path.resolve())


def _number(value, label, minimum, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{label}의 정수 범위가 올바르지 않습니다.")
    return value


def _project(project):
    return {"project": project_view(project), "project_digest": project._saved_digest}


def _error(request_id, code, message):
    # Deployment/model failures may contain a huge diagnostics block.
    return Frame({"type": "error", "request_id": request_id, "status": "error",
                  "code": code, "message": str(message)[:6000]})


class StudioBridge:
    def __init__(self, state_dir):
        self.manager = JobManager(state_dir)
        self.receipts = Path(state_dir) / "bridge-requests"
        self.recent_file = Path(state_dir) / "recent-wpf.json"
        self.closed = False
        self.cancel_timer = None
        from .tracking import TrackingViewer
        from .model_settings import model_settings
        from .vlm_settings import vlm_settings, vlm_preview, vlm_save_sample
        from .synthesis_page import synthesis_page, learned_generation
        from .diffgen_page import diffgen_page
        from .rule_generation import rule_generation

        self.tracking = TrackingViewer()
        self.commands = {
            "hello": self.hello,
            "catalog": self.catalog,
            "project_create": self.project_create,
            "project_open": self.project_open,
            "project_save": self.project_save,
            "project_recent": self.project_recent,
            "training_options": self.training_options,
            "inference_runs": self.inference_runs,
            "inference_validation_images": self.inference_validation_images,
            "precision_defaults": self.precision_defaults,
            "inference_results": self.inference_results,
            "inference_zero_alarm": self.inference_zero_alarm,
            "inference_image": self.inference_image,
            "inference_compare": self.inference_compare,
            "generation_info": self.generation_info,
            "synthesis_page": lambda data: synthesis_page(self, data),
            "diffgen_page": lambda data: diffgen_page(self, data),
            "rule_generation": lambda data: rule_generation(self, data),
            "learned_generation": lambda data: learned_generation(self, data),
            "training_history": self.training_history,
            "training_history_csv": self.training_history_csv,
            "mlflow_start": self.mlflow_start,
            "mlflow_status": lambda _: self.tracking.status(),
            "dataset_list": self.dataset_list,
            "mask_open": self.mask_open,
            "boxes_open": self.boxes_open,
            "boxes_save": self.boxes_save,
            "dataset_class_add": lambda data: self.dataset_management("dataset_class_add", data),
            "dataset_class_delete_preview": lambda data: self.dataset_management("dataset_class_delete_preview", data),
            "dataset_image_rename": lambda data: self.dataset_management("dataset_image_rename", data),
            "dataset_relink_mask": lambda data: self.dataset_management("dataset_relink_mask", data),
            "model_settings": lambda data: model_settings(self, data),
            "vlm_settings": lambda data: vlm_settings(self, data),
            "vlm_preview": lambda data: vlm_preview(self, data),
            "vlm_save_sample": lambda data: vlm_save_sample(self, data),
            "mask_save": self.mask_save,
            "mask_properties": self.mask_properties,
            "mask_components": self.mask_components,
            "key_create": self.key_create,
            "start": self.start,
            "read": self.read,
            "list": self.list_jobs,
            "job_storage": lambda _: self.manager.storage(),
            "job_archive": self.job_archive,
            "job_delete": self.job_delete,
            "cancel": self.cancel,
            "shutdown": self.shutdown,
        }

    def serve(self, source, sink):
        while not self.closed:
            try:
                request = Frame.read(source)
                if request is None:
                    break
                response = self.dispatch(request)
                try:
                    raw = response.encode()
                except WorkerProtocolError:
                    raw = _error(response_request_id(request), "response_too_large",
                                 "응답이 DVW1 프레임 한도를 넘었습니다.").encode()
                sink.write(raw)
                sink.flush()
            except WorkerProtocolError as exc:
                print(f"DeepStudio DVW1: {exc}", file=sys.stderr, flush=True)
                return 2
            except BrokenPipeError:
                break
        return 0

    def dispatch(self, request):
        request_id = response_request_id(request)
        if len(request_id) > 128:
            # Use a short error without echoing back unbounded input.
            raise WorkerProtocolError("request_id exceeds 128 characters")
        command = request.header["type"]
        try:
            handler = self.commands.get(command)
            if handler is None:
                raise BridgeError("unsupported_command", f"지원하지 않는 명령: {command}")
            if request.payload:
                def invalid_constant(value):
                    raise ValueError(f"JSON 숫자 형식 오류: {value}")

                payload = _object(json.loads(request.payload.decode("utf-8"), parse_constant=invalid_constant))
            else:
                payload = {}
            if command == "start":
                payload = dict(payload)
                kind = request.header.get("kind", payload.get("kind"))
                if "kind" in payload and payload["kind"] != kind:
                    raise ValueError("작업 형식이 프레임과 요청 내용에서 다릅니다.")
                payload["kind"] = kind
                result = handler(payload, request_id)
            else:
                result = handler(payload)
            response = json.dumps(json_value(result), ensure_ascii=False, allow_nan=False).encode("utf-8")
            return Frame({"type": "response", "request_id": request_id, "status": "ok"}, response)
        except BridgeError as exc:
            return _error(request_id, exc.code, exc)
        except FileExistsError as exc:
            return _error(request_id, "already_exists", exc)
        except FileNotFoundError as exc:
            return _error(request_id, "not_found", exc)
        except (ValueError, TypeError, KeyError) as exc:
            return _error(request_id, "invalid_request", exc)
        except (OSError, RuntimeError) as exc:
            return _error(request_id, "operation_failed", exc)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            return _error(request_id, "internal_error", exc)

    def hello(self, data):
        requested_version = data.get("protocol_version", PROTOCOL_VERSION)
        if type(requested_version) is not int or requested_version != PROTOCOL_VERSION:
            raise BridgeError("incompatible_version", f"지원 프로토콜 버전: {PROTOCOL_VERSION}")
        return {"protocol": "DVW1", "protocol_version": PROTOCOL_VERSION, "engine_version": APP_VERSION,
                "commands": sorted(self.commands), "operations": sorted(OPERATIONS)}

    def catalog(self, data):
        from gui.core.model_registry import ModelRegistry
        registry = ModelRegistry.builtin()
        return {"models": [item.to_dict() for item in registry.list(surface="desktop")]}

    def dataset_management(self, command, data):
        from .dataset_management import dispatch

        self.manager.require_idle("dataset_edit", {})
        with exclusive_file(self.manager.root / "compute.lock"):
            project = self._load_project(data.get("project_path"), data.get("project_digest"))
            return dispatch(project, command, data)

    def project_create(self, data):
        path = _path(data.get("path"), "프로젝트 폴더")
        names = data.get("class_names", [])
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError("클래스 이름 목록을 지정하세요.")
        project = ProjectManager.create_new(data["name"], data["task"], path, names)
        self._remember_project(ProjectManager.save(project))
        return _project(project)

    def project_open(self, data):
        path = _path(data.get("path"), "프로젝트", ".dvproj")
        project = ProjectManager.load(path)
        known_jobs = {run.config_snapshot.get("job_id") for run in project.runs}
        warnings = []
        reconciled = False
        for job in reversed(self.manager.list(project_path=path, limit=1000)):
            if job["kind"] != "train" or job["status"] not in TERMINAL or job["id"] in known_jobs:
                continue
            try:
                directory = self.manager.directory(job["id"])
            except FileNotFoundError:
                continue
            view = {"job": dict(job)}
            self._verify_artifacts(view["job"])
            if job["status"] == "completed" and view["job"]["status"] == "failed":
                warnings.append(view["job"]["error"])
                continue
            self._merge_project_run(view, directory)
            if "project_error" in view["job"]:
                warnings.append(view["job"]["project_error"])
            reconciled |= "project_digest" in view
        if reconciled:
            project = ProjectManager.load(path)
        from .training import dashboard_selections

        self._remember_project(path)
        return {**_project(project), "recovery_warnings": warnings, "training_dashboard": dashboard_selections(project)}

    def project_recent(self, _):
        with suppress(OSError, ValueError):
            rows = read_json(self.recent_file)
            if isinstance(rows, list):
                return {"paths": [path for path in rows[:12] if isinstance(path, str) and Path(path).is_file()]}
        return {"paths": []}

    def _remember_project(self, path):
        # Optional navigation history should never prevent opening a project.
        with suppress(OSError, RuntimeError):
            with exclusive_file(self.recent_file.with_suffix(".lock")):
                previous = self.project_recent({})["paths"]
                paths = [path, *(item for item in previous if os.path.normcase(path) != os.path.normcase(item))]
                write_json(self.recent_file, paths[:12])

    def project_save(self, data):
        expected = data.get("project_digest")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError("열어 둔 프로젝트 버전이 필요합니다.")
        project = self._load_project(data.get("project_path"), expected)
        ProjectManager.save(project)
        return _project(project)

    def _load_project(self, path, expected_digest=None):
        project = ProjectManager.load(_path(path, "프로젝트", ".dvproj"))
        if expected_digest is not None and expected_digest != project._saved_digest:
            raise BridgeError("project_conflict", "프로젝트가 변경됐습니다. 다시 열어 주세요.")
        return project

    def training_options(self, data):
        from .training import training_options

        project = ProjectManager.load(_path(data.get("project_path"), "프로젝트", ".dvproj"))
        return training_options(project, data.get("model_id"))

    def dataset_list(self, data):
        from .annotations import list_images
        project = self._load_project(data.get("project_path"))
        offset = _number(data.get("offset", 0), "이미지 읽기 위치", 0)
        limit = _number(data.get("limit", 200), "이미지 최대 표시 수", 1, 1000)
        return list_images(project, data.get("split", "train"), offset, limit,
                           search=data.get("search", ""), annotation=data.get("annotation", "all"))

    def mask_open(self, data):
        from .annotations import mask_view, read_mask
        project = self._load_project(data.get("project_path"))
        image = _path(data.get("path"), "원본 이미지")
        split = data.get("split", "train")
        document, revision = read_mask(project, image, split)
        return mask_view(project, document, image, split, revision)

    def mask_save(self, data):
        from .annotations import save_mask
        self.manager.require_idle("dataset_edit", {})
        with exclusive_file(self.manager.root / "compute.lock"):
            project = self._load_project(data.get("project_path"), data.get("project_digest"))
            image = _path(data.get("path"), "원본 이미지")
            return save_mask(project, image, data.get("split", "train"), data.get("revision"),
                             indices=data.get("indices_b64"), operations=data.get("operations"),
                             reviewed=data.get("reviewed") is True)

    def boxes_open(self, data):
        from .boxes import open_boxes

        project = self._load_project(data.get("project_path"))
        return open_boxes(project, _path(data.get("path"), "원본 이미지"), data.get("split", "train"))

    def mask_properties(self, data):
        from .annotations import update_mask_properties
        self.manager.require_idle("dataset_edit", {})
        with exclusive_file(self.manager.root / "compute.lock"):
            project = self._load_project(data.get("project_path"), data.get("project_digest"))
            return update_mask_properties(project, _path(data.get("path"), "원본 이미지"), data.get("split", "train"),
                                          data.get("revision"), data.get("object_ids"), data.get("flag"), data.get("value"))

    def mask_components(self, data):
        from .annotations import split_mask_components
        apply = data.get("apply") is True
        if apply:
            self.manager.require_idle("dataset_edit", {})
        with exclusive_file(self.manager.root / "compute.lock"):
            project = self._load_project(data.get("project_path"), data.get("project_digest"))
            return split_mask_components(project, _path(data.get("path"), "원본 이미지"), data.get("split", "train"),
                                         data.get("revision"), data.get("object_id"), apply=apply)

    def boxes_save(self, data):
        from .boxes import save_boxes

        self.manager.require_idle("dataset_edit", {})
        with exclusive_file(self.manager.root / "compute.lock"):
            project = self._load_project(data.get("project_path"), data.get("project_digest"))
            return save_boxes(project, _path(data.get("path"), "원본 이미지"), data.get("split", "train"),
                              data.get("revision"), data.get("annotations"), reviewed=data.get("reviewed") is True)

    def key_create(self, data):
        from export.model_crypto import create_key
        path = _path(data.get("path"), "암호 키", ".key")
        create_key(path)
        return {"path": path, "created": True}

    def training_history(self, data):
        from .tracking import history, history_analysis, history_overview

        project = self._load_project(data.get("project_path"))
        if data.get("overview") is True and "selected" not in data:
            return history_overview(project, _number(data.get("offset", 0), "이력 위치", 0))
        return history_analysis(project, data["selected"]) if "selected" in data else history(project)

    def training_history_csv(self, data):
        from .tracking import save_history_csv

        return save_history_csv(self._load_project(data.get("project_path")),
                                _path(data.get("path"), "학습 기록 CSV", ".csv"))

    def mlflow_start(self, data):
        return self.tracking.start(self._load_project(data.get("project_path")))

    def inference_runs(self, data):
        from .inference import saved_runs

        project = self._load_project(data.get("project_path"))
        return {"runs": saved_runs(project)}

    def _inference_source(self, data):
        from .inference import archived_results

        project = self._load_project(data.get("project_path"))
        if data.get("saved"):
            return project, archived_results(project, data.get("run_id"))
        job = self.manager.read(data["run_id"])["job"]
        if job["kind"] != "infer" or job["project_path"] != project._active_filepath:
            raise ValueError("다른 프로젝트의 추론 기록입니다.")
        return project, self.manager.directory(job["id"]) / "results"

    def inference_results(self, data):
        from .inference import review

        _number(data.get("offset", 0), "결과 시작 번호", 0)
        _number(data.get("limit", 100), "결과 단위", 1, 200)
        project, source = self._inference_source(data)
        return review(source, project_view(project), data)

    def inference_zero_alarm(self, data):
        from .inference import zero_alarm

        project, source = self._inference_source(data)
        return zero_alarm(source, project, data)

    def precision_defaults(self, data):
        from .inference import precision_defaults

        return precision_defaults(self._load_project(data.get("project_path")))

    def inference_validation_images(self, data):
        from core.inference_review import validation_images

        return {"images": validation_images(self._load_project(data.get("project_path")))}

    def inference_image(self, data):
        from .inference import review_image

        _, source = self._inference_source(data)
        return review_image(source, data.get("index"), cam=bool(data.get("cam")), region_id=data.get("region_id"),
                            size=data.get("size", 1200), detail_box=data.get("detail_box"),
                            cam_opacity=data.get("cam_opacity", .5), cam_low=data.get("cam_low", 0),
                            cam_high=data.get("cam_high", 1),
                            segment_rules=data.get("segment_rules"), raw_mask=bool(data.get("raw_mask")),
                            fast_preview=data.get("fast_preview") is True)

    def inference_compare(self, data):
        from .inference_compare import compare_archived

        project = self._load_project(data.get("project_path"))
        return compare_archived(project, data.get("run_ids"))

    def generation_info(self, data):
        from gen.project_generation import ProjectGenerationStore, class_options
        from gen.defect_generator import DEFECT_INFO

        project = self._load_project(data.get("project_path"), data.get("project_digest"))
        store = ProjectGenerationStore(project)
        key = data.get("batch_id")
        if not key:
            batches = [{"id": item["id"], "created": item["created"], "count": len(item["samples"])}
                       for item in store.batches()[:100]]
            return {"classes": class_options(project), "batches": batches, "source_classes": project.data.class_names,
                    "methods": [{"id": method.value, "label": spec["name"]} for method, spec in DEFECT_INFO.items()]}
        batch = store.load(key)
        samples = []
        for item in batch["samples"]:
            directory = store.directory("batches", key) / item["id"]
            samples.append({**item, "class_name": batch["classes"][item["class_id"]],
                            "original_path": str(directory / "original.png"),
                            "preview_path": str(directory / "image.png"),
                            "mask_path": str(directory / "changed.png")})
        return {"samples": samples, "batch_id": key}

    def _prepare(self, kind, data):
        payload = dict(data)
        payload.pop("kind", None)
        path = payload.pop("project_path", None)
        submitted = _object(payload.pop("project", {}))
        expected_digest = payload.pop("project_digest", None)
        if kind == "project_copy" and (not path or not expected_digest):
            raise ValueError("복사할 원본 프로젝트와 저장 버전이 필요합니다.")
        if path or submitted or kind in {"train", "annotation_assist", "training_probe"}:
            project = self._load_project(path or submitted.get("filepath"), expected_digest)
            if kind == "train":
                from .training import apply_training_options

                payload.pop("replay_plan", None)
                if "replay" in payload:
                    from .experiments import prepare_replay
                    if "options" in payload:
                        raise ValueError("실험 복제에서 임의 설정 변경은 지원하지 않습니다.")
                    plan = prepare_replay(project, payload.pop("replay"))
                    payload.update(replay_plan=plan, threads=plan["threads"])
                else:
                    apply_training_options(project, _object(payload.pop("options", {})))
                payload.update(persist_project=False, class_report=True, bridge_merge=True, prepare_weights=True)
            if kind == "training_probe":
                from .training import apply_training_options
                apply_training_options(project, _object(payload.pop("options", {})))
            if kind == "annotation_assist":
                payload["prepare_weights"] = True
            if kind == "infer" and project.task == "segment":
                from core.segment_defects import segment_split_dirs

                payload["segment_review"] = {**_object(payload.get("segment_review") or {}),
                                             "split_dirs": segment_split_dirs(project)}
            payload["project"] = project_view(project)
            if kind == "defect_publish":
                from .rule_generation import rule_generation_job

                payload["source_directory"] = str(rule_generation_job(self, project, payload.pop("source_job")))
            if kind in {"train", "dataset_edit", "delete_class", "project_copy"}:
                payload["project_digest"] = project._saved_digest
        elif kind in ("infer", "export"):
            payload["project"] = {}
        if "threads" in payload:
            _number(payload["threads"], "스레드", 1, 512)
        if kind == "infer":
            images = payload.get("images")
            if not isinstance(images, list) or not images:
                raise ValueError("추론 이미지가 1장 이상 필요합니다.")
            payload["images"] = [_path(image, "추론 이미지") for image in images]
            if len(set(payload["images"])) != len(images):
                raise ValueError("중복 없는 추론 이미지를 선택하세요.")
            if payload.get("key_path"):
                payload["key_path"] = _path(payload["key_path"], "암호 키", ".key")
            if "crop_mode" in payload:
                from core.inference_region import read_input_region

                payload["input_region"] = read_input_region(payload.pop("crop_mode"), payload.pop("crop_json", ""))
        if kind == "inference_archive":
            view = self.manager.read(payload["job_id"])["job"]
            payload["job"] = view
            payload["job_dir"] = str(self.manager.directory(view["id"]))
        if kind in ("infer", "export"):
            payload["weights"] = _path(payload.get("weights"), "모델 또는 체크포인트")
        if kind == "infer" and Path(payload["weights"]).suffix.lower() in {".pt", ".pth"}:
            from core.segment_defects import load_model_rules

            review = payload.get("segment_review")
            if isinstance(review, dict) and not {"min_area", "min_score", "per_class"}.intersection(review):
                payload["segment_review"] = {**(load_model_rules(payload["weights"]) or {}), **review}
        if kind == "export":
            suffix = ".dvsenc" if payload.get("encryption_key_path") else ".onnx"
            payload["output"] = _path(payload.get("output"), "내보내기 파일", suffix)
            if payload.get("encryption_key_path"):
                payload["encryption_key_path"] = _path(payload["encryption_key_path"], "암호 키", ".key")
            for field in ("validation_dir", "calibration_dir", "merge_with"):
                if payload.get(field):
                    payload[field] = _path(payload[field], field)
            if "opset" in payload:
                _number(payload["opset"], "ONNX opset", 13, 23)
            if "calibration_count" in payload:
                _number(payload["calibration_count"], "보정 이미지 수", 1, 500)
        return payload

    def start(self, data, request_id):
        kind = data.get("kind")
        if not isinstance(kind, str) or kind not in OPERATIONS:
            raise ValueError(f"지원하지 않는 작업: {kind}")
        encoded = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
        payload_hash = hashlib.sha256(encoded).hexdigest()
        request_key = hashlib.sha256(request_id.encode("utf-8")).hexdigest()
        receipt = self.receipts / f"{request_key}.json"
        with exclusive_file(receipt.with_suffix(".lock"), "같은 요청 처리 중입니다. 같은 요청 ID로 다시 조회하세요."):
            if receipt.exists():
                previous = read_json(receipt)
                if previous["payload_hash"] != payload_hash:
                    raise BridgeError("request_conflict", "같은 요청 ID에 서로 다른 작업 내용이 들어왔습니다.")
                try:
                    return self.manager.read(previous["id"])["job"]
                except FileNotFoundError:
                    return {**previous["fallback"], "id": previous["id"], "kind": kind}
            # Check invalid inputs / busy before recording an accepted operation.
            payload = self._prepare(kind, data)
            self.manager.require_idle(kind, payload)
            job_id = uuid.uuid4().hex
            reservation = {"id": job_id, "payload_hash": payload_hash,
                           "fallback": {"status": "interrupted", "error": "작업 시작 기록이 중단됐습니다."}}
            write_json(receipt, reservation)
            try:
                return self.manager.start(kind, payload, job_id=job_id)
            except (OSError, ValueError, RuntimeError) as exc:
                reservation["fallback"] = {"status": "failed", "error": str(exc)}
                write_json(receipt, reservation)
                raise

    def _verify_artifacts(self, job):
        if job["status"] != "completed":
            return
        output = job.get("output", {})
        if job["kind"] == "train":
            runs = output.get("runs", [])
            paths = [run["checkpoint_path"] for run in runs if run.get("checkpoint_path")]
        elif job["kind"] == "export":
            if output.get("encrypted"):
                paths = [output.get("output_path")]
            elif output.get("backend") == "sam2":
                paths = [output.get(key) for key in ("encoder_path", "decoder_path", "config_path")]
            else:
                paths = [output.get("output_path"), output.get("config_path")]
        elif job["kind"] == "annotation_assist":
            paths = [output.get("mask_path")]
        else:
            return
        if not paths or any(not path or not Path(path).is_file() for path in paths):
            job.update(status="failed", error="작업 완료 기록의 필수 파일을 찾을 수 없습니다.")

    def _merge_project_run(self, view, directory):
        job = view["job"]
        if job["kind"] != "train" or job["status"] not in TERMINAL:
            return
        result_file = directory / "project_result.json"
        if not result_file.is_file():
            return
        try:
            request = read_json(directory / "request.json")["payload"]
            if not request.get("bridge_merge"):
                return
            target = request["project"]["filepath"]
            original = ProjectManager.load(target)
            if any(run.config_snapshot.get("job_id") == job["id"] for run in original.runs):
                view["project_digest"] = original._saved_digest
                return
            trained = restore_project(read_json(result_file))
            new_runs = [run for run in trained.runs if run.config_snapshot.get("job_id") == job["id"]]
            if not new_runs:
                return
            if original._saved_digest != request["project_digest"]:
                raise RuntimeError("외부 변경 감지. 작업 폴더의 project_result.json에 결과를 보존했습니다.")
            # ProjectManager uses the load digest again under its save lock.
            original.runs.extend(new_runs)
            original.data.class_names = trained.data.class_names
            original.data.num_classes = trained.data.num_classes
            submitted = restore_project(request["project"])
            if not request.get("replay_plan"):
                original.model, original.training = submitted.model, submitted.training
            ProjectManager.save(original, target)
            view["project_digest"] = original._saved_digest
        except (OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
            job["project_error"] = str(exc)

    def read(self, data):
        job_id = data["job_id"]
        offset = _number(data.get("offset", 0), "로그 읽기 위치", 0)
        view = self.manager.read(job_id, offset)
        directory = self.manager.directory(job_id)
        self._verify_artifacts(view["job"])
        self._merge_project_run(view, directory)
        result_dir = directory / "results"
        if result_dir.is_dir():
            view["result_dir"] = str(result_dir)
        return view

    def list_jobs(self, data):
        path = data.get("project_path")
        if path:
            path = _path(path, "프로젝트", ".dvproj")
        limit = _number(data.get("limit", 30), "작업 최대 표시 수", 1, 1000)
        return {"jobs": self.manager.list(path, limit), "warnings": self.manager.warnings}

    def job_archive(self, data):
        job_id = data.get("job_id")
        if not isinstance(job_id, str):
            raise ValueError("작업 ID를 지정하세요.")
        path = _path(data.get("path"), "작업 ZIP", ".zip")
        return {"path": str(self.manager.export_archive(job_id, destination=path))}

    def job_delete(self, data):
        ids = data.get("job_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids):
            raise ValueError("삭제할 작업 ID를 지정하세요.")
        return self.manager.delete(list(dict.fromkeys(ids)))

    def _force_cancel(self, job_id):
        import psutil
        with self.manager.lock:
            process = self.manager.process
            if self.manager.active_id != job_id or process is None or process.poll() is not None:
                return
            try:
                parent = psutil.Process(process.pid)
                processes = parent.children(recursive=True) + [parent]
            except psutil.NoSuchProcess:
                return
            result = self.manager.directory(job_id) / "result.json"
            if not result.exists():
                write_json(result, {"status": "cancelled", "error": "",
                                    "note": "중지 요청 후 응답이 없어 계산 프로세스를 종료했습니다."})
            for item in processes:
                with suppress(psutil.NoSuchProcess):
                    item.kill()
        psutil.wait_procs(processes, timeout=5)

    def cancel(self, data):
        job_id = data["job_id"]
        job = self.manager.cancel(job_id)
        if self.manager.active_id == job_id:
            if self.cancel_timer is None or self.cancel_timer.args != (job_id,):
                if self.cancel_timer is not None:
                    self.cancel_timer.cancel()
                self.cancel_timer = threading.Timer(CANCEL_TIMEOUT, self._force_cancel, (job_id,))
                self.cancel_timer.daemon = True
                self.cancel_timer.start()
        return job

    def shutdown(self, data):
        self.closed = True
        return {"closing": True}

    def close(self):
        self.tracking.close()
        job_id = self.manager.active_id
        if job_id:
            with suppress(FileNotFoundError):
                self.cancel({"job_id": job_id})
            if self.manager.monitor is not None:
                self.manager.monitor.join(timeout=CANCEL_TIMEOUT + 2)
            self._force_cancel(job_id)
        if self.cancel_timer is not None:
            self.cancel_timer.cancel()
        self.manager.close()
