"""재판정(re-decision): INT8 판정이 애매한 영상만 FP32 로 다시 판정해, 승인한 FP32 판정이 그대로 넘어가게 한다.

사용법 (research/ptq_defect 에서):
    python redecide.py --exp <실험 폴더> [--q 0.10] [--json results/seeds/redecide.json]
                       [--figure results/seeds/fig_redecide.pdf] > results/seeds/redecide.md

라벨은 쓰지 않는다. 문턱은 검증 분할의 INT8 출력만으로, 시험 분할에서 효과를 센다.

    INT8 출력 한 장 ─┬─ 면적 애매도  a = |log2(가장 큰 덩어리 면적 / A_min)|   (덩어리가 없으면 ∞ = 애매하지 않음)
                    └─ 확률 애매도  p = |가장 큰 결함 확률 − 0.5|
    검증 분할에서 a 가 가장 작은 q/2, p 가 가장 작은 q/2 의 경계값을 문턱으로 잡는다 (모델 × 실행 × 변환마다)
    시험 영상이 둘 중 하나라도 문턱 안이면 → FP32 로 다시 돌려 그 판정을 쓴다 (나머지는 INT8 판정 그대로)

    a 는 판정 규칙(면적 ≥ A_min 인 덩어리가 있으면 결함)의 경계까지의 거리, p 는 argmax 마스크가 생기거나
    사라지는 경계까지의 거리다. 판정은 이 두 경계 근처에서만 바뀔 수 있다.

나오는 것
    1. 방향: 전부-INT8 108개(3 데이터셋 × 3 시드 × 3 모델 × 보정 4)의 시험 판정 변화 수와 나빠짐/좋아짐
       (나빠짐 = FP32 는 맞고 INT8 은 틀림, 좋아짐 = 그 반대; results.json 의 decision_flips 와 대조)
    2. FP32 끼리의 차이: 같은 모델을 시드만 바꿔 학습한 FP32 들의 시험 판정이 몇 % 다른가
    3. 재판정 q 에서: 재판정 비율, 남는 판정 변화·나빠짐, 같은 비율을 무작위로 재판정할 때의 기댓값
    4. 곡선: q 를 바꿔 가며 면적만 / 확률만 / 둘 다 / 무작위 (가로 = 시험 영상 중 재판정 비율 = 시간 예산)
    5. 배포: 결함 보정 INT8 + 재판정의 1스레드 속도 (지연은 시드 0 에서만 쟀다: 구조와 입력 크기가 같으면
       시드와 무관하므로 같은 데이터셋의 시드 0 latency_t1.json 을 쓴다)
       속도 = t_FP32 / (t_INT8 + r · t_FP32),  r = 시험 영상 중 재판정 비율
    6. 정상 영상만으로 잡은 문턱 (결함이 드문 실제 라인): 문턱을 검증 분할의 정상 영상 출력만으로 정한다.
       재판정 비율은 정상 / 결함 / 전체 시험 영상으로 나눠 세고, 속도는 정상 시험 영상의 재판정 비율로 계산한다.
       정상 검증 영상 중 덩어리가 있는 것이 q/2 보다 적으면 면적 문턱은 관측된 가장 큰 면적 여유로 대신한다
       (threshold() 의 대체 규칙). 문턱만 정상 영상으로 잡을 뿐, INT8 보정은 여전히 결함 영상 16장을 쓴다.
    7. FP32 기준 모델의 시험 미검률(결함 영상 중 놓친 비율) · 오검률(정상 영상 중 결함 판정 비율), 시드 3개 평균
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# (데이터셋, 시드, 저장소 결과 폴더, 실험 작업 폴더, 데이터 폴더, A_min)
RUNS = [("KolektorSDD2", 0, "results", "main", "ksdd2", 32),
        ("KolektorSDD2", 1, "results/seeds/ksdd2_s1", "seeds/ksdd2_s1", "ksdd2", 32),
        ("KolektorSDD2", 2, "results/seeds/ksdd2_s2", "seeds/ksdd2_s2", "ksdd2", 32),
        ("VisA", 0, "results/visa", "visa", "visa_data", 8),
        ("VisA", 1, "results/seeds/visa_s1", "seeds/visa_s1", "visa_data", 8),
        ("VisA", 2, "results/seeds/visa_s2", "seeds/visa_s2", "visa_data", 8),
        ("MVTec AD", 0, "results/mvtec", "mvtec", "mvtec_data", 32),
        ("MVTec AD", 1, "results/seeds/mvtec_s1", "seeds/mvtec_s1", "mvtec_data", 32),
        ("MVTec AD", 2, "results/seeds/mvtec_s2", "seeds/mvtec_s2", "mvtec_data", 32)]
MODELS = ["unet_resnet18", "unet_mobilenetv2", "vmamba_cnn_seg"]
LABEL = {"unet_resnet18": "U-Net ResNet18", "unet_mobilenetv2": "U-Net MobileNetV2", "vmamba_cnn_seg": "CNN + VSS"}
INT8 = ["int8_normal", "int8_natural", "int8_balanced", "int8_defect"]
Q_GRID = [0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]


# ── 영상마다의 특징 ─────────────────────────────────────────────
def features(npz_path, split, min_area):
    """한 변환의 한 분할: 영상마다 (판정, 가장 큰 덩어리 면적, 가장 큰 결함 확률)."""
    data = np.load(npz_path)
    h, w = (int(v) for v in data["shape"])
    decision, largest = [], []
    for packed in data[f"{split}_masks"]:
        mask = np.unpackbits(packed)[:h * w].reshape(h, w)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] if count > 1 else np.zeros(0, int)
        largest.append(int(areas.max()) if areas.size else 0)
        decision.append(bool((areas >= min_area).any()))
    return {"decision": np.array(decision), "largest": np.array(largest),
            "score": data[f"{split}_scores"].astype(np.float64), "names": list(data[f"{split}_names"])}


def labels(data_dir, split):
    folder = data_dir / ("app/masks/val" if split == "val" else "test/masks")
    names = sorted(p.stem for p in folder.glob("*.png"))
    return names, np.array([bool((cv2.imread(str(folder / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 0).any())
                            for n in names])


def load_run(exp, cache_dir, run):
    """한 실행의 모든 모델 · 변형(FP32 + 전부-INT8 4개) 특징을 읽는다 (캐시)."""
    ds, seed, _, work, data_name, min_area = run
    cache = cache_dir / f"{work.replace('/', '_')}.npz"
    if cache.is_file():
        stored = np.load(cache, allow_pickle=True)["runs"].item()
        return stored
    out = {"labels": {}}
    for split in ("val", "test"):
        out["labels"][split] = labels(exp / data_name, split)
    for model in MODELS:
        pred_dir = exp / work / "results" / model / "predictions"
        out[model] = {}
        for variant in ["fp32"] + INT8:
            out[model][variant] = {split: features(pred_dir / f"{variant}.npz", split, min_area)
                                   for split in ("val", "test")}
            for split in ("val", "test"):     # 예측과 정답의 파일 순서가 같은지
                if out[model][variant][split]["names"] != out["labels"][split][0]:
                    raise ValueError(f"{work} {model} {variant} {split}: 순서가 다릅니다")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, runs=np.array(out, dtype=object))
    return out


# ── 애매도와 재판정 ─────────────────────────────────────────────
def ambiguity(f, min_area):
    """(면적 애매도, 확률 애매도). 작을수록 판정 경계에 가깝다. 덩어리가 없으면 면적 애매도는 ∞."""
    with np.errstate(divide="ignore"):
        area = np.where(f["largest"] > 0, np.abs(np.log2(np.maximum(f["largest"], 1) / min_area)), np.inf)
    return area, np.abs(f["score"] - 0.5)


def threshold(values, fraction):
    """검증 값에서 가장 작은 fraction 의 경계값 (그 이하를 애매하다고 본다). fraction = 0 이면 아무것도 고르지 않는다."""
    if fraction <= 0:
        return -np.inf
    ordered = np.sort(values)
    k = int(np.ceil(fraction * len(ordered))) - 1
    value = ordered[min(max(k, 0), len(ordered) - 1)]
    if not np.isfinite(value):                  # 덩어리 있는 영상이 fraction 보다 적으면: 덩어리 있는 영상 전부
        finite = ordered[np.isfinite(ordered)]
        value = finite.max() if finite.size else -np.inf
    return value


def flags(int8, min_area, q, method, val_mask=None):
    """시험 영상 중 FP32 로 재판정할 것 (불리언). method: area / prob / both.
    val_mask 를 주면 그 검증 영상(예: 정상 영상)의 출력만으로 문턱을 잡는다."""
    va, vp = ambiguity(int8["val"], min_area)
    if val_mask is not None:
        va, vp = va[val_mask], vp[val_mask]
    ta, tp = ambiguity(int8["test"], min_area)
    qa = {"area": q, "prob": 0.0, "both": q / 2}[method]
    qp = {"area": 0.0, "prob": q, "both": q / 2}[method]
    return (ta <= threshold(va, qa)) | (tp <= threshold(vp, qp))


def area_fallback(int8, min_area, q, val_mask=None):
    """면적 문턱이 대체 규칙으로 정해졌나 (문턱 영상 중 덩어리 있는 것이 q/2 보다 적을 때)."""
    va, _ = ambiguity(int8["val"], min_area)
    if val_mask is not None:
        va = va[val_mask]
    ordered = np.sort(va)
    k = int(np.ceil(q / 2 * len(ordered))) - 1
    return q > 0 and not np.isfinite(ordered[min(max(k, 0), len(ordered) - 1)])


def count(fp32, int8, truth, redo=None):
    """시험 판정 변화 수, 나빠짐, 좋아짐 (redo 가 참인 영상은 FP32 판정으로 바뀐다)."""
    final = int8.copy() if redo is None else np.where(redo, fp32, int8)
    changed = final != fp32
    worse = changed & (fp32 == truth)
    return int(changed.sum()), int(worse.sum()), int((changed & ~worse).sum())


# ── 실행 ─────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--q", type=float, default=0.10, help="재판정 예산: 검증에서 애매하다고 볼 비율 (면적·확률에 q/2 씩)")
    ap.add_argument("--cache", type=Path, default=None, help="특징 캐시 폴더 (기본: <실험>/redecide_cache)")
    ap.add_argument("--json", type=Path, default=HERE / "results/seeds/redecide.json")
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()
    cache = args.cache or args.exp / "redecide_cache"
    runs = [(run, load_run(args.exp, cache, run)) for run in RUNS]
    result = {"q": args.q}

    # 1. 방향 (+ results.json 과 대조)
    total = worse = better = 0
    mismatch = []
    for run, data in runs:
        ds, seed, res_dir, *_ = run
        stored = json.load(open(HERE / res_dir / "results.json"))
        truth = data["labels"]["test"][1]
        for model in MODELS:
            fp = data[model]["fp32"]["test"]["decision"]
            for v in INT8:
                c, w, b = count(fp, data[model][v]["test"]["decision"], truth)
                total, worse, better = total + c, worse + w, better + b
                if c != stored[model][v]["test"]["decision_flips"]:
                    mismatch.append((ds, seed, model, v, c, stored[model][v]["test"]["decision_flips"]))
    result["direction"] = {"models": 108, "changed": total, "worse": worse, "better": better,
                           "mismatch_with_results_json": mismatch}
    print("## 1. 판정 변화의 방향 (전부-INT8 108개, 시험 분할)\n")
    print(f"- 바뀐 판정 {total}건: 나빠짐 {worse}, 좋아짐 {better}"
          f" (results.json 의 decision_flips 와 다른 모델 {len(mismatch)}개)\n")

    # 2. FP32 끼리 (시드만 다름)
    print("## 2. 시드만 바꾼 FP32 끼리의 시험 판정 차이\n")
    print("| 데이터셋 | 모델 | 시드 0–1 | 0–2 | 1–2 |\n|---|---|---|---|---|")
    pair_rows = []
    for ds in ("KolektorSDD2", "VisA", "MVTec AD"):
        by_seed = {run[1]: data for run, data in runs if run[0] == ds}
        for model in MODELS:
            cells = []
            for a, b in ((0, 1), (0, 2), (1, 2)):
                da = by_seed[a][model]["fp32"]["test"]["decision"]
                db = by_seed[b][model]["fp32"]["test"]["decision"]
                rate = float((da != db).mean())
                pair_rows.append({"dataset": ds, "model": model, "seeds": [a, b], "rate": rate})
                cells.append(f"{100 * rate:.1f}%")
            print(f"| {ds} | {LABEL[model]} | " + " | ".join(cells) + " |")
    rates = [r["rate"] for r in pair_rows]
    result["fp32_seed_pairs"] = {"rows": pair_rows, "min": min(rates), "max": max(rates)}
    print(f"\n범위 {100 * min(rates):.1f}–{100 * max(rates):.1f}%\n")

    # 3·4. 재판정 (q 와 곡선)
    def evaluate(q, method):
        tot = {"changed": 0, "worse": 0, "redo": 0, "images": 0, "random_changed": 0.0, "random_worse": 0.0}
        for run, data in runs:
            min_area = run[5]
            truth = data["labels"]["test"][1]
            for model in MODELS:
                fp = data[model]["fp32"]["test"]["decision"]
                for v in INT8:
                    int8 = data[model][v]
                    redo = flags(int8, min_area, q, method)
                    c, w, _ = count(fp, int8["test"]["decision"], truth, redo)
                    c0, w0, _ = count(fp, int8["test"]["decision"], truth)
                    r = float(redo.mean())
                    tot["changed"] += c
                    tot["worse"] += w
                    tot["redo"] += int(redo.sum())
                    tot["images"] += len(redo)
                    tot["random_changed"] += c0 * (1 - r)          # 같은 비율을 무작위로 고를 때의 기댓값
                    tot["random_worse"] += w0 * (1 - r)
        tot["redo_rate"] = tot["redo"] / tot["images"]
        return tot

    main_q = evaluate(args.q, "both")
    result["at_q"] = main_q
    print(f"## 3. 재판정 q = {100 * args.q:.0f}% (면적 {100 * args.q / 2:.0f}% + 확률 {100 * args.q / 2:.0f}%, 문턱은 검증 분할)\n")
    print(f"- 시험 영상 중 재판정 {100 * main_q['redo_rate']:.1f}%")
    print(f"- 판정 변화 {total} → {main_q['changed']} (같은 비율 무작위: {main_q['random_changed']:.0f})")
    print(f"- 나빠짐 {worse} → {main_q['worse']} (무작위: {main_q['random_worse']:.0f})\n")

    curve = {m: [] for m in ("area", "prob", "both")}
    print("## 4. 곡선 (가로 = 시험 영상 중 재판정 비율)\n")
    print("| q | 면적만: 재판정 / 남은 변화 | 확률만 | 둘 다 | 무작위(둘 다와 같은 비율) |\n|---|---|---|---|---|")
    for q in Q_GRID:
        cells = []
        for m in ("area", "prob", "both"):
            t = evaluate(q, m)
            curve[m].append({"q": q, "redo_rate": t["redo_rate"], "changed": t["changed"], "worse": t["worse"],
                             "random_changed": t["random_changed"]})
            cells.append(f"{100 * t['redo_rate']:.1f}% / {t['changed']}")
        cells.append(f"{curve['both'][-1]['random_changed']:.0f}")
        print(f"| {100 * q:.0f}% | " + " | ".join(cells) + " |")
    result["curve"] = curve

    # 5. 배포: 결함 보정 INT8 + 재판정
    print(f"\n## 5. 결함 보정 INT8 + 재판정 q = {100 * args.q:.0f}%: 1스레드 속도 (27개 모델 × 실행)\n")
    print("| 모델 | 속도 중앙값 [범위] | INT8 만 | 시험 판정 변화: INT8 → 재판정 | 재판정 비율 중앙값 [범위] |")
    print("|---|---|---|---|---|")
    deploy = {}
    seed0 = {run[0]: run[3] for run in RUNS if run[1] == 0}
    for model in MODELS:
        speed, plain, before, after, rr = [], [], 0, 0, []
        for run, data in runs:
            ds, seed, _, work, _, min_area = run
            lat = json.load(open(args.exp / seed0[ds] / "results" / model / "latency_t1.json"))
            truth = data["labels"]["test"][1]
            fp = data[model]["fp32"]["test"]["decision"]
            int8 = data[model]["int8_defect"]
            redo = flags(int8, min_area, args.q, "both")
            r = float(redo.mean())
            t32, t8 = lat["fp32"]["median_ms"], lat["int8_defect"]["median_ms"]
            speed.append(t32 / (t8 + r * t32))
            plain.append(t32 / t8)
            before += count(fp, int8["test"]["decision"], truth)[0]
            after += count(fp, int8["test"]["decision"], truth, redo)[0]
            rr.append(r)
        deploy[model] = {"speedup_median": st.median(speed), "speedup_min": min(speed), "speedup_max": max(speed),
                         "int8_only_median": st.median(plain), "changed_before": before, "changed_after": after,
                         "redo_rate_median": st.median(rr), "redo_rate_min": min(rr), "redo_rate_max": max(rr)}
        print(f"| {LABEL[model]} | {st.median(speed):.2f}× [{min(speed):.2f}–{max(speed):.2f}] | "
              f"{st.median(plain):.2f}× | {before} → {after} | "
              f"{100 * st.median(rr):.1f}% [{100 * min(rr):.1f}–{100 * max(rr):.1f}] |")
    result["deploy_defect"] = deploy

    # 6. 정상 영상만으로 잡은 문턱
    print(f"\n## 6. 정상 검증 영상만으로 잡은 문턱, q = {100 * args.q:.0f}% (결함이 드문 실제 라인)\n")
    changed0 = changed1 = fallback = 0
    redo_n = redo_d = n_n = n_d = 0
    per_model = {m: [0, 0] for m in MODELS}
    for run, data in runs:
        min_area = run[5]
        truth = data["labels"]["test"][1]
        val_normal = ~data["labels"]["val"][1]
        for model in MODELS:
            fp = data[model]["fp32"]["test"]["decision"]
            for v in INT8:
                int8 = data[model][v]
                redo = flags(int8, min_area, args.q, "both", val_normal)
                fallback += area_fallback(int8, min_area, args.q, val_normal)
                c0 = count(fp, int8["test"]["decision"], truth)[0]
                c1 = count(fp, int8["test"]["decision"], truth, redo)[0]
                changed0, changed1 = changed0 + c0, changed1 + c1
                per_model[model][0] += c0
                per_model[model][1] += c1
                redo_n += int(redo[~truth].sum())
                redo_d += int(redo[truth].sum())
                n_n += int((~truth).sum())
                n_d += int(truth.sum())
    seed0 = {run[0]: run[3] for run in RUNS if run[1] == 0}
    normal_speed = {}
    for model in MODELS:
        vals = []
        for run, data in runs:
            lat = json.load(open(args.exp / seed0[run[0]] / "results" / model / "latency_t1.json"))
            truth = data["labels"]["test"][1]
            redo = flags(data[model]["int8_defect"], run[5], args.q, "both", ~data["labels"]["val"][1])
            r = float(redo[~truth].mean())                          # 정상 시험 영상 중 재판정 비율
            t32, t8 = lat["fp32"]["median_ms"], lat["int8_defect"]["median_ms"]
            vals.append(t32 / (t8 + r * t32))
        normal_speed[model] = st.median(vals)
    result["normal_only_thresholds"] = {
        "changed_before": changed0, "changed_after": changed1,
        "redo_rate_normal": redo_n / n_n, "redo_rate_defective": redo_d / n_d,
        "redo_rate_all": (redo_n + redo_d) / (n_n + n_d), "area_fallback_models": fallback,
        "per_model": {m: {"before": a, "after": b} for m, (a, b) in per_model.items()},
        "defect_int8_speedup_normal_images_median": normal_speed}
    print(f"- 판정 변화 {changed0} → {changed1} ({100 * (1 - changed1 / changed0):.0f}% 제거)")
    print(f"- 재판정: 정상 시험 영상 {100 * redo_n / n_n:.1f}%, 결함 시험 영상 {100 * redo_d / n_d:.1f}%, "
          f"전체 {100 * (redo_n + redo_d) / (n_n + n_d):.1f}%")
    print(f"- 면적 문턱을 대체 규칙(관측된 가장 큰 면적 여유)으로 정한 모델: {fallback}/108")
    print("- 모델별 판정 변화: " + ", ".join(f"{LABEL[m]} {a} → {b} ({100 * (1 - b / a):.0f}%)"
                                          for m, (a, b) in per_model.items()))
    print("- 결함 보정 INT8 + 재판정, 정상 영상 기준 1스레드 속도 중앙값: "
          + ", ".join(f"{LABEL[m]} {v:.2f}×" for m, v in normal_speed.items()))

    # 7. FP32 기준 모델의 미검 · 오검
    print("\n## 7. FP32 기준 모델의 시험 미검률 / 오검률 (영상 판정, 시드 3개 평균)\n")
    print("| 데이터셋 | " + " | ".join(LABEL[m] for m in MODELS) + " |\n|---|---|---|---|")
    fp32_err = {}
    for ds in ("KolektorSDD2", "VisA", "MVTec AD"):
        cells = []
        for model in MODELS:
            miss, alarm = [], []
            for run, data in runs:
                if run[0] != ds:
                    continue
                truth = data["labels"]["test"][1]
                d = data[model]["fp32"]["test"]["decision"]
                miss.append(float((~d & truth).sum() / truth.sum()))
                alarm.append(float((d & ~truth).sum() / (~truth).sum()))
            fp32_err[f"{ds}|{model}"] = {"miss": float(np.mean(miss)), "false_alarm": float(np.mean(alarm))}
            cells.append(f"{100 * np.mean(miss):.1f} / {100 * np.mean(alarm):.1f}%")
        print(f"| {ds} | " + " | ".join(cells) + " |")
    result["fp32_errors"] = fp32_err

    args.json.write_text(json.dumps(result, indent=1, ensure_ascii=False,
                                    default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    if args.figure:
        draw(curve, total, args.figure)


def draw(curve, total, path):
    """곡선 그림: 가로 = 재판정 비율(시간 예산), 세로 = 남은 시험 판정 변화 (전부-INT8 108개 합)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2 = "#1f1f1f", "#5f5f5f"
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.35, 2.1))
    styles = {"area": ("Area margin only", "#1b9e77", "s"), "prob": ("Probability margin only", "#d95f02", "^"),
              "both": ("Both (q/2 each)", "#1f5fbf", "o")}
    for m, (label, color, marker) in styles.items():
        x = [100 * p["redo_rate"] for p in curve[m]]
        y = [100 * p["changed"] / total for p in curve[m]]
        ax.plot(x, y, color=color, marker=marker, ms=3, lw=1.2, label=label, zorder=3)
    xs = np.linspace(0, max(100 * p["redo_rate"] for m in curve for p in curve[m]), 50)
    ax.plot(xs, 100 - xs, color=INK2, lw=1.0, ls="--", label="Random images", zorder=2)
    both10 = next(p for p in curve["both"] if abs(p["q"] - 0.10) < 1e-9)
    ax.plot(100 * both10["redo_rate"], 100 * both10["changed"] / total, marker="o", ms=8, mfc="none",
            mec=INK, mew=1.0, zorder=4)
    # 고리 = q = 10% (수치는 그림 설명에 쓴다; 글자를 넣으면 범례·곡선과 겹친다)
    ax.set_xlabel("Test images re-decided in FP32 (%)")
    ax.set_ylabel("Decision changes left (%)")
    ax.set_ylim(-3, 103)
    ax.set_xlim(-1, 34.5)        # 마지막 점(33.4%)까지 보이고, 오른쪽 끝 눈금 "35" 가 잘리지 않게 그 눈금은 빼 둔다
    ax.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
    # 범례는 무작위 점선(위)과 q=10% 글자(아래) 사이 빈 곳에
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(1.0, 0.64))
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
