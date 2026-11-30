"""Opt-in RAMP-inspired layer-wise ONNX segmentation quantization experiment.

No automatic tolerance relaxation and no changes to default application exports.
Public ORT QDQ graph; deployment still takes FP32 NCHW and returns FP32 logits.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def segmentation_metrics(expected, predicted, classes):
    expected, predicted = np.asarray(expected), np.asarray(predicted)
    if expected.shape != predicted.shape or expected.size == 0:
        raise ValueError("Non-empty masks with identical shapes required")
    if not np.isin(expected, list(range(classes))+[255]).all() or not np.isin(predicted, range(classes)).all():
        raise ValueError("Mask contains an invalid class")
    valid = expected != 255
    matrix = np.bincount((expected[valid].astype(np.int64)*classes+predicted[valid]).flatten(),
                         minlength=classes*classes).reshape(classes, classes)
    rows = []
    for c in range(classes):
        tp = int(matrix[c, c]); support = int(matrix[c].sum()); prediction = int(matrix[:, c].sum())
        union = support+prediction-tp
        rows.append({"class_id":c, "support":support, "predicted_pixels":prediction,
                     "iou":tp/union if union else None, "recall":tp/support if support else None})
    fg = [r["iou"] for r in rows[1:] if r["support"] > 0]
    normal = (np.all((expected == 0) | ~valid, axis=(1, 2)) & np.any(valid, axis=(1, 2))
              if expected.ndim == 3 else [])
    normal_pred = np.where(valid[normal], predicted[normal], 0) if len(normal) else np.empty(0)
    return {"per_class": rows, "foreground_mean_iou":float(np.mean(fg)) if fg else None,
            "normal_images":int(np.sum(normal)),
            "normal_images_with_any_fp":int(np.any(normal_pred.reshape(len(normal_pred), -1) != 0, axis=1).sum()) if len(normal_pred) else 0,
            "normal_false_positive_pixels":int(np.count_nonzero(normal_pred))}


def balanced_jsd(reference, candidate, labels):
    """Mean pixel probability JSD per supported GT class, then class-balanced mean.

    Natural log, bounded [0, ln(2)]. Not JSD of argmax or of class histograms.
    """
    a, b, y = np.asarray(reference), np.asarray(candidate), np.asarray(labels)
    if a.ndim != 4 or a.shape != b.shape or y.shape != (a.shape[0], *a.shape[2:]):
        raise ValueError("Expected matched NCHW logits and NHW labels")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite logits")
    if not np.isin(y, list(range(a.shape[1]))+[255]).all():
        raise ValueError("Invalid ground-truth class")
    def probabilities(x):
        x = x.astype(np.float64); x -= x.max(1, keepdims=True)
        x = np.exp(x); return x/x.sum(1, keepdims=True)
    p, q = probabilities(a), probabilities(b)
    m = .5*(p+q)
    eps = np.finfo(np.float64).tiny
    jsd = .5*(p*(np.log(np.maximum(p, eps))-np.log(np.maximum(m, eps))) +
              q*(np.log(np.maximum(q, eps))-np.log(np.maximum(m, eps)))).sum(1)
    rows = [float(jsd[y == c].mean()) if (y == c).any() else None for c in range(a.shape[1])]
    if all(value is None for value in rows):
        raise ValueError("No labelled pixels for sensitivity")
    return {"balanced_jsd":float(np.mean([v for v in rows if v is not None])),
            "pixel_mean_jsd":float(jsd[y != 255].mean()), "class_jsd":rows}


def cluster_policies(rows, ks=(2, 3, 4)):
    """Deterministic 1D Lloyd clustering; quantize prefixes of low-JSD clusters."""
    names = [row["node"] for row in rows]
    values = np.array([row["balanced_jsd"] for row in rows], dtype=np.float64)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any() or len(set(names)) != len(names):
        raise ValueError("Unique nodes with finite nonnegative sensitivities required")
    policies, seen = [], set()
    for k in ks:
        k = min(k, len(np.unique(values)))
        if k < 2:
            continue
        centers = np.quantile(values, np.linspace(0, 1, k))
        for _ in range(100):
            groups = np.abs(values[:, None]-centers).argmin(1)
            updated = np.sort([values[groups == i].mean() if (groups == i).any() else centers[i] for i in range(k)])
            if np.allclose(updated, centers, rtol=1e-10, atol=0):
                break
            centers = updated
        groups = np.abs(values[:, None]-centers).argmin(1)
        for keep in range(1, k):
            nodes = tuple(sorted(name for name, group in zip(names, groups) if group < keep))
            if not nodes or len(nodes) == len(names) or nodes in seen:
                continue
            seen.add(nodes)
            policies.append({"name":f"mixed_k{k}_low{keep}", "nodes":list(nodes),
                             "centers":centers.tolist(), "float_nodes":[n for n in names if n not in nodes]})
    return policies


def quality_gate(reference, candidate, max_drop=.01):
    """Absolute IoU/recall decline <= 1 percentage point for EACH defect class."""
    if not 0 <= max_drop <= 1:
        raise ValueError("Invalid quality tolerance")
    if len(reference["per_class"]) != len(candidate["per_class"]):
        raise ValueError("Class count mismatch")
    failures = []
    for a, b in zip(reference["per_class"][1:], candidate["per_class"][1:]):
        if not a["support"] or a["iou"] is None or a["iou"] <= 0 or a["support"] != b["support"]:
            failures.append(f"class {a['class_id']}: missing/invalid foreground reference")
            continue
        for metric in ("iou", "recall"):
            value = b[metric]
            if value is None or not np.isfinite(value) or value < a[metric]-max_drop:
                failures.append(f"class {a['class_id']}: {metric} drop > {max_drop}")
    if candidate["normal_false_positive_pixels"] > reference["normal_false_positive_pixels"]:
        failures.append("normal false-positive pixels increased")
    return {"passed": not failures, "max_absolute_drop":max_drop, "failures":failures}


def _save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split(work, name):
    with np.load(Path(work)/"data"/f"{name}.npz") as data:
        return data["inputs"], data["masks"]


def _session(path, threads, backend="ort", config=None):
    import onnxruntime as ort
    from onnx_session import cpu_session_options
    if backend == "openvino":
        from precision_benchmark import _OpenVINOSession
        return _OpenVINOSession(path, config["input_name"], config["output_names"],
                               [1, config["input_channels"], config["input_height"], config["input_width"]], threads)
    ort.disable_telemetry_events()
    return ort.InferenceSession(str(path), cpu_session_options(num_threads=threads, graph_optimization_level="all"),
                                providers=["CPUExecutionProvider"])


def _outputs(session, inputs, config):
    outputs = []
    for sample in inputs:
        result = session.run(config["output_names"], {config["input_name"]:sample[None]})[0]
        if result.shape != (1, config["num_classes"], *sample.shape[-2:]) or not np.isfinite(result).all():
            raise ValueError("Segmentation output must be finite full-resolution NCHW logits")
        outputs.append(result)
    return np.concatenate(outputs)


def _timing(session, inputs, config, iterations=30, warmup=5):
    feed = {config["input_name"]: inputs[0:1]}
    for _ in range(warmup):
        session.run(config["output_names"], feed)
    elapsed = []
    for i in range(iterations):
        feed[config["input_name"]] = inputs[i % len(inputs):i % len(inputs)+1]
        start = time.perf_counter()
        session.run(config["output_names"], feed)
        elapsed.append((time.perf_counter()-start)*1000)
    return {"median_ms":float(np.median(elapsed)), "p95_ms":float(np.percentile(elapsed, 95)),
            "warmup":warmup, "iterations":iterations, "samples_ms":elapsed,
            "scope":"runtime call, resident NCHW FP32 input; excludes preprocessing, argmax, IO, compilation"}


def _validate_data(work):
    """Reject copied/overlapping splits, shape errors, stale manifests and NaNs."""
    manifest = json.loads((work/"data/manifest.json").read_text())
    seen = set()
    for split, row in manifest["splits"].items():
        with np.load(work/"data"/f"{split}.npz") as data:
            x, y, rgb = data["inputs"], data["masks"], data["rgb"]
            if x.ndim != 4 or x.shape[1] != 3 or y.shape != (len(x), *x.shape[2:]) or not np.isfinite(x).all():
                raise ValueError(f"Invalid input/mask arrays: {split}")
            hashes = [hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest() for a, b in zip(rgb, y)]
            if (hashes != row["sha256"] or len(x) != row["count"] or
                    len(set(hashes)) != len(hashes) or any(h in seen for h in hashes)):
                raise ValueError(f"Duplicate, altered or overlapping split: {split}")
            mean = np.array([.485, .456, .406], np.float32)
            std = np.array([.229, .224, .225], np.float32)
            expected = ((rgb.astype(np.float32)/255-mean)/std).transpose(0, 3, 1, 2)
            if not np.array_equal(x, expected):
                raise ValueError(f"Preprocessing mismatch: {split}")
            seen.update(hashes)
    return manifest


def optimize(work, threads=4):
    """Scan every quantizable ONNX node; save sensitivity and cluster candidates.

    Calibration cache is private to this model/data/settings hash. A cache from a
    different model must never be reused, even though ORT does not check this.
    """
    import inspect
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    work = Path(work); _validate_data(work)
    if "calibration_cache_path" not in inspect.signature(quantize_static).parameters:
        raise RuntimeError("This experiment requires ORT with calibration_cache_path support (tested 1.29.0)")
    config = json.loads((work/"model.json").read_text(encoding="utf-8"))
    if config["task"] != "segment" or config.get("encryption"):
        raise ValueError("Unencrypted segmentation FP32 export required; encrypt after optimization")
    source = work / config["model_path"]
    out = work/"mixed_precision"; out.mkdir(exist_ok=True)
    settings = {"source_sha256":_sha(source), "calibration_sha256":_sha(work/"data/calibration.npz"),
                "selection_sha256":_sha(work/"data/selection.npz"),
                "normal_selection_sha256":_sha(work/"data/normal_selection.npz"),
                "ort":ort.__version__, "threads":threads, "format":"QDQ", "activations":"uint8",
                "weights":"int8", "per_channel":True, "op_types":["Conv", "MatMul", "Gemm"]}
    provenance = out/"provenance.json"
    if provenance.exists() and json.loads(provenance.read_text()) != settings:
        raise ValueError("Stale mixed_precision folder: model/data/runtime/settings changed; use a new work folder")
    _save(provenance, settings)
    prepared = out/"prepared.onnx"
    if not prepared.exists():
        # Do not optimize away the architecture's layer names before sensitivity scanning.
        quant_pre_process(str(source), str(prepared), skip_optimization=True, skip_symbolic_shape=True)
    graph = onnx.load(str(prepared))
    nodes = [{"node":n.name, "op_type":n.op_type} for n in graph.graph.node if n.op_type in settings["op_types"]]
    if not nodes or any(not r["node"] for r in nodes) or len({r["node"] for r in nodes}) != len(nodes):
        raise ValueError("Quantizable nodes need unique non-empty names")
    del graph; gc.collect()
    x, y = _split(work, "selection"); nx, ny = _split(work, "normal_selection")
    x, y = np.concatenate((x, nx)), np.concatenate((y, ny))
    calibration, _ = _split(work, "calibration")

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.items = iter(calibration)
        def __len__(self):
            return len(calibration)
        def set_range(self, start_index, end_index):
            self.items = iter(calibration[start_index:end_index])
        def get_next(self):
            sample = next(self.items, None)
            return None if sample is None else {config["input_name"]: sample[None]}

    def quantize(path, selected):
        if not selected:
            # ORT interprets [] as ALL nodes, not NO nodes.
            raise ValueError("Empty node list must use the original FP32 graph")
        temporary = path.with_suffix(".pending.onnx")
        try:
            quantize_static(str(prepared), str(temporary), Reader(), quant_format=QuantFormat.QDQ,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                            op_types_to_quantize=settings["op_types"], nodes_to_quantize=selected,
                            calibration_cache_path=out/"ranges.json", extra_options={"CalibStridedMinMax":1})
            onnx.checker.check_model(str(temporary))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    session = _session(source, threads)
    reference = _outputs(session, x, config)
    ref_metrics = segmentation_metrics(y, reference.argmax(1), config["num_classes"])
    if not quality_gate(ref_metrics, ref_metrics)["passed"]:
        raise ValueError("FP32 reference does not detect every foreground class; train before optimizing")
    del session; gc.collect()
    rows_path = out/"sensitivity.json"
    rows = json.loads(rows_path.read_text()) if rows_path.exists() else []
    completed = {r["node"] for r in rows}
    all_path = out/"all_int8.onnx"
    if not all_path.exists():
        print(f"Calibrating {len(nodes)} Conv/MatMul/Gemm nodes once", flush=True)
        quantize(all_path, [r["node"] for r in nodes])
    for index, row in enumerate(nodes, 1):
        if row["node"] in completed:
            continue
        start = time.perf_counter()
        temporary = out/"single_node.onnx"
        quantize(temporary, [row["node"]])
        session = _session(temporary, threads)
        actual = _outputs(session, x, config)
        measurement = {**row, **balanced_jsd(reference, actual, y),
                       "metrics":segmentation_metrics(y, actual.argmax(1), config["num_classes"]),
                       "seconds":time.perf_counter()-start}
        rows.append(measurement); _save(rows_path, rows)
        del session, actual; gc.collect(); temporary.unlink()
        print(f"Sensitivity {index}/{len(nodes)}: {row['node']} JSD={measurement['balanced_jsd']:.6g}", flush=True)
    if {r["node"] for r in rows} != {r["node"] for r in nodes}:
        raise ValueError("Sensitivity rows do not match this graph")
    policies = [{"name":"fp32", "path":str(source.resolve()), "nodes":[]},
                {"name":"all_int8", "path":str(all_path.resolve()), "nodes":[r["node"] for r in nodes]}]
    for policy in cluster_policies(rows):
        path = out/f"{policy['name']}.onnx"
        quantize(path, policy["nodes"])
        policies.append({**policy, "path":str(path.resolve())})
        print(f"Built {policy['name']}: INT8 {len(policy['nodes'])}/{len(nodes)}", flush=True)
    _save(out/"policies.json", {"reference_selection":ref_metrics, "quantizable_nodes":len(nodes),
                               "policies":policies, "method":"OAT class-balanced JSD / 1D K-means"})


def evaluate_experiment(work, threads=4, iterations=30):
    """Lock the fastest quality-qualified policy on selection data, then test."""
    import importlib.util
    import platform
    import subprocess
    import onnxruntime as ort
    work = Path(work); data_manifest = _validate_data(work)
    config = json.loads((work/"model.json").read_text())
    out = work/"mixed_precision"
    policies = json.loads((out/"policies.json").read_text())
    provenance = json.loads((out/"provenance.json").read_text())
    for path, key in [(work/config["model_path"], "source_sha256"),
                      (work/"data/calibration.npz", "calibration_sha256"),
                      (work/"data/selection.npz", "selection_sha256"),
                      (work/"data/normal_selection.npz", "normal_selection_sha256")]:
        if _sha(path) != provenance[key]:
            raise ValueError(f"Model/data changed since sensitivity analysis: {path.name}")
    if threads != provenance["threads"] or ort.__version__ != provenance["ort"]:
        raise ValueError("Use the same ORT version and threads as the sensitivity scan")
    x, y = _split(work, "selection"); nx, ny = _split(work, "normal_selection")
    x, y = np.concatenate((x, nx)), np.concatenate((y, ny))
    report = {"model":"dinov2_vitb14_seg", "data":data_manifest, "platform":platform.platform(),
              "machine":platform.machine(), "onnxruntime":ort.__version__, "threads":threads,
              "shape":[1, config["input_channels"], config["input_height"], config["input_width"]],
              "provenance":provenance, "runtimes":{}, "production_accuracy_verified":False,
              "windows_i7_measured":False, "quantizable_nodes":policies["quantizable_nodes"]}
    try:
        report["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        report["cpu"] = platform.processor()
    backends = ["ort"]
    if importlib.util.find_spec("openvino"):
        import openvino as ov
        report["openvino"] = ov.__version__
        backends.append("openvino")
    for backend in backends:
        rows = {}
        # Two reversed-order rounds reduce ordering/thermal bias; one session at a time.
        for round_index in range(2):
            order = policies["policies"] if round_index == 0 else list(reversed(policies["policies"]))
            for policy in order:
                name = policy["name"]
                session = None
                try:
                    session = _session(policy["path"], threads, backend, config)
                    timing = _timing(session, x, config, iterations=iterations)
                    if round_index == 0:
                        outputs = _outputs(session, x, config)
                        metrics = segmentation_metrics(y, outputs.argmax(1), config["num_classes"])
                        rows[name] = {"name":name, "int8_nodes":len(policy["nodes"]), "rounds":[],
                                      "selection":metrics, "size_bytes":Path(policy["path"]).stat().st_size,
                                      "sha256":_sha(policy["path"])}
                        del outputs
                    rows[name]["rounds"].append(timing)
                    print(f"{backend} round {round_index+1} {name}: {timing['median_ms']:.2f} ms", flush=True)
                except Exception as exc:
                    rows[name] = {"name":name, "error":f"{type(exc).__name__}: {exc}"}
                    print(f"{backend} {name}: {exc}", flush=True)
                finally:
                    session = None; gc.collect()
                report["runtimes"][backend] = {"candidates":rows}
                _save(out/"results.in_progress.json", report)
        if "error" in rows["fp32"]:
            report["runtimes"][backend]["error"] = "FP32 runtime failed; no comparison possible"
            continue
        for row in rows.values():
            if "error" in row:
                continue
            durations = [t for r in row["rounds"] for t in r["samples_ms"]]
            row["median_ms"] = float(np.median(durations)); row["p95_ms"] = float(np.percentile(durations, 95))
            row["gate"] = quality_gate(rows["fp32"]["selection"], row["selection"])
        eligible = [r for r in rows.values() if r.get("gate", {}).get("passed")]
        if not eligible:
            raise ValueError("No valid foreground baseline in this runtime")
        winner = min(eligible, key=lambda r:r["median_ms"])
        # <5% timing change is not sufficient reason to change precision.
        if winner["median_ms"] > rows["fp32"]["median_ms"]*.95:
            winner = rows["fp32"]
        mixed = [r for r in eligible if r["name"].startswith("mixed_")]
        best_mixed = min(mixed, key=lambda r:r["median_ms"])["name"] if mixed else None
        runtime = report["runtimes"][backend]
        runtime.update(selected=winner["name"], best_mixed=best_mixed,
                       selection_rule="per-class IoU/recall drop <= .01, normal FP pixels not increased, then latency; >=5% gain over FP32")
        # Persist locked choice BEFORE opening held-out images.
        _save(out/f"{backend}.selection.json", runtime)
        tx, ty = _split(work, "test"); nx, ny = _split(work, "normal_test")
        tx, ty = np.concatenate((tx, nx)), np.concatenate((ty, ny))
        tested = {"fp32", "all_int8", winner["name"]}
        if best_mixed:
            tested.add(best_mixed)
        for policy in policies["policies"]:
            if policy["name"] not in tested or "error" in rows[policy["name"]]:
                continue
            session = _session(policy["path"], threads, backend, config)
            outputs = _outputs(session, tx, config)
            prediction = outputs.argmax(1)
            rows[policy["name"]]["test"] = segmentation_metrics(ty, prediction, config["num_classes"])
            np.savez_compressed(out/f"{backend}.{policy['name']}.test.npz", predicted=prediction.astype(np.uint8))
            del session, outputs; gc.collect()
        for name in tested:
            if name in rows and "test" in rows[name]:
                rows[name]["test_gate"] = quality_gate(rows["fp32"]["test"], rows[name]["test"])
        runtime["selected_test_gate_passed"] = rows[winner["name"]]["test_gate"]["passed"]
        # No second choice based on test data. A failed test means not accepted.
        runtime["accepted"] = bool(runtime["selected_test_gate_passed"])
        if runtime["accepted"]:
            chosen = next(p for p in policies["policies"] if p["name"] == winner["name"])
            runtime["deployment_config"] = str(publish_candidate(work, config, chosen, backend, runtime, threads))
        _save(out/"results.in_progress.json", report)
    _save(out/"results.json", report)
    return report


def publish_candidate(work, original, policy, runtime_name, evidence, threads):
    """Keep native JSON/FP32 tensor contracts. Quantization is NOT FP32 equivalence."""
    import shutil
    from model_version import stamp_model_version
    if not evidence.get("accepted") or evidence.get("selected") != policy["name"]:
        raise ValueError("Only the locked candidate passing held-out verification may be published")
    out = Path(work)/"mixed_precision"
    config = copy.deepcopy(original)
    target = out/f"selected_{runtime_name}.onnx"
    source = Path(policy["path"])
    if source.resolve() == target.resolve():
        raise ValueError("Cannot overwrite candidate graph")
    shutil.copyfile(source, target)
    config["model_path"] = target.name
    metadata = config.setdefault("export", {})
    metadata["fp32_verification"] = original.get("verification")
    metadata["precision"] = "int8" if policy["nodes"] else "float32"
    if policy["nodes"] and "verification_tolerance" in metadata:
        metadata["fp32_verification_tolerance"] = metadata.pop("verification_tolerance")
    metadata["quantization"] = {"format":"QDQ", "policy":"segmentation_layerwise_jsd_kmeans_v1",
                                "nodes_to_quantize":policy["nodes"], "experimental":True,
                                "selection_runtime":runtime_name.removeprefix("refined_"), "selection_threads":threads,
                                "source_sha256":_sha(Path(work)/original["model_path"]),
                                "production_accuracy_verified":False}
    # Record tested options; never silently force OpenVINO in an ORT native loader.
    metadata["verification_policy"] = "synthetic_segmentation_quality_compared_v1"
    config["verification"] = "int8_compared" if policy["nodes"] else original.get("verification", "passed")
    stamp_model_version(config)
    path = target.with_suffix(".json")
    _save(path, config)
    return path
