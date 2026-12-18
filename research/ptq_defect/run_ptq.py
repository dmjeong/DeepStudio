"""RQ1~RQ4 실험: 앱의 INT8·RAMP 변환을 조건별로 만들고, 결함 단위로 평가한다.

    단계 (각각 따로 실행할 수 있다)
      resample <model>  보정 조건마다 무작위로 다시 뽑은 보정 세트로 INT8 (반복성, 별도 결과 폴더에)
      quant   <model>   보정 조건 4가지(normal / natural / balanced / defect)로 INT8 모델 (앱 내보내기와 같은 quantize_segment)
      scope   <model>   네트워크 부분(SS2D / 인코더 / 디코더)만 INT8 → 어느 부분이 판정을 바꾸는지 (RQ3)
      ramp    <model>   민감도 측정 조건별 RAMP 혼합 정밀도 모델 (앱의 benchmark_ramp.create_candidate)
                          probe-normal   : 정상 영상, 정답 없음 → FP32 예측 = 거의 배경 (main 브랜치 방식과 같은 상황)
                          probe-defectpred: 결함 영상, 정답 없음 → FP32 예측으로 결함 타일 선택
                          probe-defectgt : 결함 영상 + 정답 마스크 (wpf 브랜치 방식)
                        층별 민감도(JSD)도 기록 → RQ3
      eval    <model>   FP32·INT8·RAMP 전부를 검증(169장)·시험(1,004장)에서 실행해 예측 저장
      latency <model>   ONNX Runtime CPU 지연 (같은 입력, 중앙값)
      analyze           결함 단위 지표·FP32 대비 판정 변화·게이트 결과 → results.json, tables.md

    결함 단위 판정 (앱의 분할 판정과 같은 형태)
      예측 마스크 = argmax, 8-연결 덩어리 중 면적 ≥ min_area(기본 32px)만 결함으로 남김
      정답 결함을 찾음 = 정답 덩어리와 겹치는 예측 결함이 있음
      오검출 = 어느 정답과도 겹치지 않는 예측 결함
      영상 판정 = 예측 결함이 하나라도 있으면 불량
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "gui"), str(ROOT / "python")]

CALIBRATIONS = ("normal", "natural", "balanced", "defect")


# ── 변환 ─────────────────────────────────────────────────────
def stage_quant(args):
    from export.quantize_onnx import quantize_segment
    fp32 = args.models_root / args.model / "fp32" / "model.json"
    for name in args.calibs:
        target = args.results / args.model / f"int8_{name}" / "model.json"
        if target.is_file() and not args.force:
            continue
        if target.parent.exists():
            shutil.rmtree(target.parent)
        target.parent.mkdir(parents=True)
        started = time.perf_counter()
        quantize_segment(fp32, args.data / "calib" / name, count=16, output_json=target, benchmark_only=True,
                         log=lambda m: None)
        print(f"{args.model} int8_{name}: {time.perf_counter() - started:.0f}s", flush=True)


COUNTS = {"normal": (0, 16), "natural": (2, 14), "balanced": (8, 8), "defect": (16, 0)}   # (결함, 정상) 장 수


def stage_resample(args):
    """보정 세트를 조건마다 args.draws번 무작위로 다시 뽑아 INT8을 만든다 (RQ1 반복성).

    같은 조건 안에서의 판정 변화 흩어짐(뽑기 사이)과 조건 사이의 차이를 비교하기 위한 것.
    영상은 학습 분할에서만 뽑고, 결과는 args.results(본 실험과 다른 폴더)에 rs_<조건>_<k>로 둔다.
    """
    import random
    from export.quantize_onnx import quantize_segment
    fp32 = args.models_root / args.model / "fp32" / "model.json"
    images = sorted((args.data / "app" / "images" / "train").glob("*.png"))
    masks = args.data / "app" / "masks" / "train"
    defect, normal = [], []
    for path in images:
        (defect if cv2.imread(str(masks / path.name), cv2.IMREAD_GRAYSCALE).any() else normal).append(path)
    for name in args.calibs:
        bad, good = COUNTS[name]
        for k in range(args.draws):
            target = args.results / args.model / f"rs_{name}_{k}" / "model.json"
            if target.is_file() and not args.force:
                continue
            rng = random.Random(f"{args.resample_seed}-{name}-{k}")
            chosen = rng.sample(defect, bad) + rng.sample(normal, good)
            folder = args.results / args.model / "_rs_calib" / f"{name}_{k}"
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True)
            for path in chosen:                      # 원본을 복사하지 않고 연결만 한다
                (folder / path.name).symlink_to(path)
            if target.parent.exists():
                shutil.rmtree(target.parent)
            target.parent.mkdir(parents=True)
            quantize_segment(fp32, folder, count=16, output_json=target, benchmark_only=True, log=lambda m: None)
            (target.parent / "calibration.txt").write_text("\n".join(p.name for p in chosen), encoding="utf-8")
            print(f"{args.model} rs_{name}_{k}: 결함 {bad} + 정상 {good}", flush=True)


PROBES = {
    "probe-normal": ("normal", None),
    "probe-defectpred": ("defect", None),
    "probe-defectgt": ("defect", "defect"),
}


def stage_ramp(args):
    import export.benchmark_ramp as ramp
    import export.ramp_blocks as blocks
    if args.extra_bridges:
        # 실험용: INT8 구간을 이어 줄 연산을 늘린다 (앱 기본은 Add·Relu·MaxPool 등만).
        # Clip(ReLU6), Concat(U-Net 스킵), Resize(업샘플)에서 구간이 끊겨 RAMP가 2층에 그치는지 확인한다.
        blocks.BRIDGES = tuple(dict.fromkeys((*blocks.BRIDGES, *args.extra_bridges)))
    suffix = "_xb" if args.extra_bridges else ""
    fp32 = args.models_root / args.model / "fp32" / "model.json"
    cfg = json.loads(fp32.read_text(encoding="utf-8"))
    test_paths = sorted((args.data / "test" / "images").glob("*.png")) + sorted(
        (args.data / "app" / "images" / "val").glob("*.png"))
    for probe in args.probes:
        images, masks = PROBES[probe]
        out = args.results / args.model / f"ramp{suffix}_{args.ramp_calib}_{probe}"
        if (out / "model.json").is_file() and not args.force:
            continue
        if out.exists():
            shutil.rmtree(out)
        work = out / "work"
        work.mkdir(parents=True)
        # 층별 민감도 기록 (RQ3): 진행 메시지의 노드 이름 + _sensitivity 반환값
        scores, current = {}, {"node": None}
        original = ramp._sensitivity

        def recording(*a, **k):
            value = original(*a, **k)
            if current["node"]:
                scores[current["node"]] = float(value)
            return value

        def progress(message):
            if message.startswith("RAMP 민감도 ") and " · " in message:
                current["node"] = message.split(" · ", 1)[1]
            else:
                current["node"] = None
            with (out / "ramp.log").open("a", encoding="utf-8") as stream:
                stream.write(message + "\n")

        ramp._sensitivity = recording
        started = time.perf_counter()
        try:
            manifest = ramp.create_candidate(
                fp32, cfg, args.data / "calib" / args.ramp_calib, work, test_paths, progress=progress,
                sensitivity_dir=args.data / "calib" / images,
                sensitivity_mask_dir=(args.data / "calib_masks" / masks) if masks else None, selection_threads=4)
        finally:
            ramp._sensitivity = original
        # 평가에 쓸 배포 폴더로 복사 (모델 + JSON)
        config = json.loads(Path(manifest).read_text(encoding="utf-8"))
        shutil.copy2(Path(manifest).parent / config["model_path"], out / config["model_path"])
        (out / "model.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        (out / "sensitivity.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
        shutil.copy2(work / "shared-minmax" / "int8.json", out / "shared_int8.json")
        shutil.rmtree(work)
        q = config["export"]["quantization"]
        print(f"{args.model} {out.name}: {time.perf_counter() - started:.0f}s · INT8 노드 {len(q['nodes_to_quantize'])}/"
              f"{q['eligible_nodes']} · {q['selection']['selected']}", flush=True)


def _scope_nodes(names, scope):
    """부분 INT8 범위 (RQ3): 노드 이름으로 네트워크 부분을 나눈다.

        ss2d      VMamba SS2D 블록 안의 투영층 (이름에 '/op/')
        encoder   백본 (이름이 /backbone, /stem, /enc… 로 시작: CNN+VSS, ResNet18 U-Net, MobileNetV2 U-Net)
        decoder   그 밖 (디코더·세부 경로·헤드)
    """
    ss2d = {n for n in names if "/op/" in n}
    encoder = {n for n in names if n.startswith(("/backbone", "/stem", "/enc"))}
    decoder = set(names) - encoder
    chosen = {"no_ss2d": set(names) - ss2d, "ss2d_only": ss2d,
              "encoder_only": encoder, "decoder_only": decoder}[scope]
    return [n for n in names if n in chosen]


def stage_scope(args):
    """앱 RAMP와 같은 공통 보정 범위로, 지정한 부분의 Conv·MatMul·Gemm만 INT8로 만든 모델."""
    import onnx
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    import export.benchmark_ramp as ramp
    from export.quantize_onnx import _set_hw, quantization_input
    from export.ramp_blocks import HEAVY_OPS

    fp32 = args.models_root / args.model / "fp32" / "model.json"
    cfg = json.loads(fp32.read_text(encoding="utf-8"))
    test_paths = sorted((args.data / "test" / "images").glob("*.png")) + sorted(
        (args.data / "app" / "images" / "val").glob("*.png"))
    work = args.results / args.model / f"_scope_work_{args.ramp_calib}"
    work.mkdir(parents=True, exist_ok=True)
    base_path = Path(ramp.prepare_baseline(fp32, cfg, args.data / "calib" / args.ramp_calib, work, test_paths,
                                           progress=lambda m: None))
    cache = base_path.parent / "ranges.json"
    flexible = base_path.parent / "prepared.onnx"
    graph_path = flexible if flexible.is_file() else fp32.parent / cfg["model_path"]
    names = [n.name for n in onnx.load(str(graph_path)).graph.node if n.op_type in HEAVY_OPS]
    for scope in args.scopes:
        selected = _scope_nodes(names, scope)
        out = args.results / args.model / f"scope_{args.ramp_calib}_{scope}"
        # SS2D가 없는 CNN에서 no_ss2d는 '모든 무거운 연산 INT8'과 같아 진단 의미가 없다 → 만들지 않음
        duplicate = len(selected) == len(names)
        if not selected or duplicate or ((out / "model.json").is_file() and not args.force):
            print(f"{args.model} {out.name}: 건너뜀 (노드 {len(selected)}개)", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        target = out / "model.onnx"
        quantize_static(quantization_input(graph_path), str(target), None, quant_format=QuantFormat.QDQ,
                        op_types_to_quantize=list(HEAVY_OPS), nodes_to_quantize=selected,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                        calibration_cache_path=cache, extra_options={"CalibStridedMinMax": 1})
        if flexible.is_file():                       # 앱 RAMP처럼 배포 입력 크기로 고정
            model = onnx.load(str(target))
            _set_hw(model, cfg["input_height"], cfg["input_width"])
            onnx.save(model, str(target))
        config = {**cfg, "model_path": target.name, "verification": "benchmark_only",
                  "export": {**cfg.get("export", {}), "precision": "mixed_int8_fp32",
                             "quantization": {"scope": scope, "nodes_to_quantize": selected, "eligible_nodes": len(names)}}}
        (out / "model.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        print(f"{args.model} {out.name}: INT8 노드 {len(selected)}/{len(names)}", flush=True)


# ── 실행·평가 ─────────────────────────────────────────────────
def _session(config_path, threads):
    import onnxruntime as ort
    from runtime.onnx_session import cpu_session_options
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    ort.disable_telemetry_events()
    session = ort.InferenceSession(str(Path(config_path).parent / config["model_path"]),
                                   cpu_session_options(num_threads=threads, graph_optimization_level="all"),
                                   providers=["CPUExecutionProvider"])
    return config, session


def _variants(args):
    rows = [("fp32", args.models_root / args.model / "fp32" / "model.json")]
    for folder in sorted((args.results / args.model).glob("*/model.json")):
        rows.append((folder.parent.name, folder))
    return rows


def predict(config, session, image):
    from export.quantize_onnx import judgement_region, preprocess
    region = judgement_region(config, image)
    tensor = preprocess(config, region)
    output = (config.get("output_names") or [config["output_name"]])[0]
    logits = session.run([output], {config["input_name"]: tensor})[0][0]
    w, h = config["preprocessing"]["whole_image"]["scaled"]
    logits = logits[:, :h, :w].astype(np.float64)
    logits -= logits.max(axis=0, keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(axis=0, keepdims=True)
    return prob.argmax(axis=0).astype(np.uint8), prob[1].astype(np.float32)


def stage_eval(args):
    for name, config_path in _variants(args):
        out = args.results / args.model / "predictions" / f"{name}.npz"
        if out.is_file() and not args.force:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        config, session = _session(config_path, args.threads)
        store = {}
        for split, folder in (("val", args.data / "app" / "images" / "val"), ("test", args.data / "test" / "images")):
            paths = sorted(folder.glob("*.png"))
            masks, scores, probs = [], [], []
            for path in paths:
                pred, prob = predict(config, session, cv2.imread(str(path), cv2.IMREAD_COLOR))
                masks.append(np.packbits(pred.astype(bool)))
                scores.append(float(prob.max()))
                probs.append(np.round(prob * 255).astype(np.uint8))
            store[f"{split}_names"] = np.array([p.stem for p in paths])
            store[f"{split}_masks"] = np.stack(masks)
            store[f"{split}_scores"] = np.array(scores, np.float32)
            store[f"{split}_prob"] = np.stack(probs)               # 결함 확률 (0~255) — 경계 분석용
        store["shape"] = np.array(pred.shape)
        np.savez_compressed(out, **store)
        print(f"{args.model} eval {name}", flush=True)


def stage_latency(args):
    rows = {}
    for name, config_path in _variants(args):
        config, session = _session(config_path, args.threads)
        tensor = np.random.default_rng(0).standard_normal(
            (1, config["input_channels"], config["input_height"], config["input_width"])).astype(np.float32)
        output = (config.get("output_names") or [config["output_name"]])[0]
        for _ in range(5):
            session.run([output], {config["input_name"]: tensor})
        times = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            session.run([output], {config["input_name"]: tensor})
            times.append(1000 * (time.perf_counter() - started))
        size = (Path(config_path).parent / config["model_path"]).stat().st_size
        rows[name] = {"median_ms": float(np.median(times)), "p90_ms": float(np.percentile(times, 90)),
                      "threads": args.threads, "model_mb": size / 1e6}
        print(f"{args.model} {name}: {rows[name]['median_ms']:.1f} ms", flush=True)
    target = args.results / args.model / f"latency_t{args.threads}.json"
    target.write_text(json.dumps(rows, indent=1), encoding="utf-8")


# ── 분석 ─────────────────────────────────────────────────────
def _components(mask, min_area):
    count, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return ids, keep, count


def _touched(ids, other):
    """ids의 덩어리 중 other(불리언 마스크)와 겹치는 덩어리 번호 집합 (0 제외)."""
    touched = np.unique(ids[other])
    return touched[touched > 0]


def image_metrics(pred, truth, min_area):
    """한 장: (찾은 정답 수, 정답 수, 오검출 수, 영상 판정, 남긴 예측 마스크).

    덩어리마다 영상 전체를 다시 훑지 않고, 겹치는 픽셀의 덩어리 번호를 한 번에 모은다 (오검출이 많은 모델에서도 빠름).
    """
    ids, keep, count = _components(pred, min_area)
    kept = keep[ids]
    gt_ids, _, gt_count = _components(truth, 1)
    found = len(_touched(gt_ids, kept))
    hit = np.zeros(count, bool)
    hit[_touched(ids, truth > 0)] = True
    false = int((keep & ~hit)[1:].sum())
    return found, gt_count - 1, false, bool(kept.any()), kept


def average_precision(scores, labels):
    order = np.argsort(-scores)
    labels = labels[order]
    tp = np.cumsum(labels)
    precision = tp / np.arange(1, len(labels) + 1)
    return float((precision * labels).sum() / max(1, labels.sum()))


def evaluate_variant(pred_file, truth, split, min_area, reference=None):
    data = np.load(pred_file)
    shape = tuple(data["shape"])
    masks = data[f"{split}_masks"]
    out = {"found": 0, "defects": 0, "false": 0, "tp_img": 0, "fp_img": 0, "fn_img": 0, "tn_img": 0,
           "inter": 0, "union": 0}
    decisions, kept_all = [], []
    for i, packed in enumerate(masks):
        pred = np.unpackbits(packed)[:shape[0] * shape[1]].reshape(shape)
        gt = truth[i]
        found, defects, false, decision, kept = image_metrics(pred, gt, min_area)
        out["found"] += found
        out["defects"] += defects
        out["false"] += false
        positive = bool(gt.any())
        out["tp_img" if decision and positive else "fp_img" if decision else "fn_img" if positive else "tn_img"] += 1
        out["inter"] += int(((pred > 0) & (gt > 0)).sum())
        out["union"] += int(((pred > 0) | (gt > 0)).sum())
        decisions.append(decision)
        kept_all.append(kept)
    labels = np.array([bool(g.any()) for g in truth])
    out["ap"] = average_precision(data[f"{split}_scores"], labels)
    out["iou"] = out["inter"] / max(1, out["union"])
    out["recall"] = out["found"] / max(1, out["defects"])
    out["image_recall"] = out["tp_img"] / max(1, out["tp_img"] + out["fn_img"])
    out["image_fpr"] = out["fp_img"] / max(1, out["fp_img"] + out["tn_img"])
    if reference is not None:
        ref_decisions, ref_kept, ref_masks = reference
        flips = sum(a != b for a, b in zip(decisions, ref_decisions))
        added = removed = 0
        agree = []
        for i, kept in enumerate(kept_all):
            other = ref_kept[i]
            a_ids, _, a_count = _components(kept, 1)
            b_ids, _, b_count = _components(other, 1)
            added += (a_count - 1) - len(_touched(a_ids, other))      # FP32에 없던 결함
            removed += (b_count - 1) - len(_touched(b_ids, kept))     # FP32에 있던 결함이 사라짐
            pred = np.unpackbits(masks[i])[:shape[0] * shape[1]].reshape(shape)
            agree.append(float((pred == ref_masks[i]).mean()))
        # 뒤집힌 판정의 방향: 정상 영상에서 오검출이 생겼나/사라졌나, 결함 영상에서 놓쳤나/새로 찾았나
        positive = [bool(g.any()) for g in truth]
        pairs = list(zip(positive, ref_decisions, decisions))
        out.update(decision_flips=int(flips), components_added=int(added), components_removed=int(removed),
                   pixel_agreement=float(np.mean(agree)),
                   alarm_added=sum(1 for p, a, b in pairs if not p and not a and b),
                   alarm_removed=sum(1 for p, a, b in pairs if not p and a and not b),
                   detection_lost=sum(1 for p, a, b in pairs if p and a and not b),
                   detection_gained=sum(1 for p, a, b in pairs if p and not a and b))
    return out, (decisions, kept_all, [np.unpackbits(m)[:shape[0] * shape[1]].reshape(shape) for m in masks])


def load_truth(args, split):
    folder = args.data / ("app/masks/val" if split == "val" else "test/masks")
    names = sorted(p.stem for p in folder.glob("*.png"))
    return names, [cv2.imread(str(folder / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 0 for n in names]


def stage_analyze(args):
    results = {}
    truths = {split: load_truth(args, split) for split in ("val", "test")}
    for model_dir in sorted(p for p in args.results.iterdir() if (p / "predictions").is_dir()):
        model = model_dir.name
        results[model] = {}
        files = sorted((model_dir / "predictions").glob("*.npz"))
        names = [f.stem for f in files]
        if "fp32" not in names:
            continue
        for split in ("val", "test"):
            truth_names, truth = truths[split]
            stored = list(np.load(model_dir / "predictions" / "fp32.npz")[f"{split}_names"])
            if stored != truth_names:
                raise ValueError(f"{model} {split}: 예측과 정답 파일 순서가 다릅니다")
            base, reference = evaluate_variant(model_dir / "predictions" / "fp32.npz", truth, split, args.min_area)
            results[model].setdefault("fp32", {})[split] = base
            for f in files:
                if f.stem == "fp32":
                    continue
                row, _ = evaluate_variant(f, truth, split, args.min_area, reference)
                results[model].setdefault(f.stem, {})[split] = row
        for kind in ("latency_t4", "latency_t1"):
            path = model_dir / f"{kind}.json"
            if path.is_file():
                for name, row in json.loads(path.read_text()).items():
                    results[model].setdefault(name, {})[kind] = row
        for folder in model_dir.glob("ramp_*"):
            s = folder / "sensitivity.json"
            if s.is_file():
                config = json.loads((folder / "model.json").read_text())
                q = config["export"]["quantization"]
                results[model].setdefault(folder.name, {})["ramp"] = {
                    "int8_nodes": len(q["nodes_to_quantize"]), "eligible": q["eligible_nodes"],
                    "selected": q["selection"]["selected"], "labels": q["selection_labels"],
                    "sensitivity": json.loads(s.read_text())}
    args.results.joinpath("results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps({m: {v: {k: round(r["test"][k], 4) for k in ("recall", "false", "ap", "iou")
                               if k in r.get("test", {})} for v, r in rows.items() if "test" in r}
                      for m, rows in results.items()}, indent=1, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["quant", "resample", "ramp", "scope", "eval", "latency", "analyze"])
    parser.add_argument("--model", default="unet_resnet18")
    parser.add_argument("--data", type=Path, required=True, help="prepare_ksdd2.py 출력 폴더")
    parser.add_argument("--models-root", type=Path, required=True, help="train_models.py 출력 폴더")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--calibs", nargs="+", default=list(CALIBRATIONS))
    parser.add_argument("--probes", nargs="+", default=list(PROBES))
    parser.add_argument("--ramp-calib", default="normal")
    parser.add_argument("--draws", type=int, default=5, help="resample: 조건마다 보정 세트를 다시 뽑는 횟수")
    parser.add_argument("--resample-seed", default="0")
    parser.add_argument("--extra-bridges", nargs="*", default=[], help="RAMP 구간 연결 연산 추가 (실험용)")
    parser.add_argument("--scopes", nargs="+", default=["no_ss2d", "ss2d_only", "encoder_only", "decoder_only"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--min-area", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    {"quant": stage_quant, "resample": stage_resample, "ramp": stage_ramp, "scope": stage_scope, "eval": stage_eval, "latency": stage_latency,
     "analyze": stage_analyze}[args.stage](args)


if __name__ == "__main__":
    main()
