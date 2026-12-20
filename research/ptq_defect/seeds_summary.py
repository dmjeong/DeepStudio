"""학습 시드 반복 결과를 모아, 논문의 주장이 시드를 바꿔도 유지되는지 본다.

사용법:
    python seeds_summary.py --run <데이터셋> <시드> <results.json> [--run ...] [--json out.json] > out.md

예)
    python seeds_summary.py \
      --run KolektorSDD2 0 results/results.json \
      --run KolektorSDD2 1 exp/seeds/ksdd2_s1/results/results.json \
      --run KolektorSDD2 2 exp/seeds/ksdd2_s2/results/results.json

출력
  1) 게이트: 데이터셋 × 시드마다 해로운 변형 수, 평균 게이트가 통과시킨 수, 판정 게이트가 놓친 수, 오거부
  2) 모델별: FP32 영상 AP, 전체 INT8 판정 변화(최소–최대), McNemar 유의 수, RAMP 판정 변화,
             인코더만·디코더만 INT8 판정 변화, 정상 보정의 결함 IoU 변화(FP32 대비)
  3) 심각도: 해로운 변형을 테스트 판정 변화 수(0, 1, 2–4, 5 이상)로 나누어 판정 게이트가 통과시킨 수와,
     '검증 n장이 독립 표본'이라 볼 때 기대되는 통과 수 Σ(1 − p)^n (p = 테스트 판정 변화율)를 나란히 보인다.
     둘이 비슷하면 판정 게이트의 놓침은 검증셋 크기로 설명된다 (n장 무변화의 보증은 약 3/n까지).
  4) 주장 점검: 시드마다 참/거짓
       non_additive   MobileNetV2 인코더만 INT8의 판정 변화 > 전체 INT8 최댓값
       ss2d_least     CNN+VSS의 SS2D만 INT8 판정 변화 < CNN 부분(인코더만·디코더만·no_ss2d) 최솟값
       avg_blind      평균 게이트가 해로운 변형의 절반 넘게 통과
       decision_catch 판정 게이트가 해로운 변형의 90% 이상 거부
"""
import argparse
import json
from statistics import mean, stdev   # 시드 3개의 퍼짐: 표본 표준편차(n−1)

from stats import analyse
from summarize import NAMES, gates

MODELS = ["unet_resnet18", "unet_mobilenetv2", "vmamba_cnn_seg"]
INT8 = ["int8_normal", "int8_natural", "int8_balanced", "int8_defect"]
RAMP = ["ramp_normal_probe-normal", "ramp_normal_probe-defectpred", "ramp_normal_probe-defectgt"]


def flips(rows, name):
    row = rows.get(name)
    return None if row is None or "test" not in row else row["test"]["decision_flips"]


def model_row(rows, stats_rows):
    """한 모델·한 시드의 요약 숫자."""
    fp = rows["fp32"]["test"]
    int8 = [flips(rows, k) for k in INT8 if flips(rows, k) is not None]
    ramp = [flips(rows, k) for k in RAMP if flips(rows, k) is not None]
    sig = sum(1 for v in stats_rows if v["variant"] in INT8 and v["mcnemar_p"] < 0.05)
    normal_iou = rows["int8_normal"]["test"]["iou"] - fp["iou"] if "int8_normal" in rows else None
    others = [rows[k]["test"]["iou"] - fp["iou"] for k in INT8[1:] if k in rows]
    return {
        "fp32_ap": fp["ap"], "fp32_recall": fp["recall"],
        "int8_flips": [min(int8), max(int8)] if int8 else None,
        "int8_mcnemar_significant": sig,
        "ramp_flips": [min(ramp), max(ramp)] if ramp else None,
        "encoder_only": flips(rows, "scope_normal_encoder_only"),
        "decoder_only": flips(rows, "scope_normal_decoder_only"),
        "no_ss2d": flips(rows, "scope_normal_no_ss2d"),
        "ss2d_only": flips(rows, "scope_normal_ss2d_only"),
        "normal_calib_iou_change": normal_iou,
        "other_calib_iou_change": [min(others), max(others)] if others else None,
    }


def gate_totals(results):
    """데이터셋·시드 하나의 게이트 합계 (stats.analyse와 같은 해로움 정의)."""
    s = analyse(results)["summary"]
    return {"variants": s["variants"], "harmful": s["harmful"],
            "average_accepted_harmful": s["average_gate_accepted_harmful"],
            "decision_accepted_harmful": s["decision_gate_accepted_harmful"],
            "not_harmful": s["not_harmful"], "decision_false_rejections": s["decision_gate_false_rejections"]}


# 0 = 영상 판정은 그대로인데 결함 성분을 잃은 경우 (해로움 정의의 lost > 0). 기대 통과는 p = 0이라 1로 센다.
BINS = [(0, 0, "0"), (1, 1, "1"), (2, 4, "2–4"), (5, 10 ** 9, "≥5")]


def split_size(rows, split):
    """해당 split의 영상 수 (영상 판정 혼동행렬 합). 모델과 무관하게 같다."""
    r = rows["fp32"][split]
    return r["tp_img"] + r["fp_img"] + r["fn_img"] + r["tn_img"]


def severity(results):
    """해로운 변형을 테스트 판정 변화 수로 묶고, 판정 게이트의 실제·기대 통과 수를 센다.

    기대 통과 = Σ (1 − p)^n_val, p = 테스트 판정 변화 수 / n_test.
    변형의 '참' 판정 변화율이 p일 때 검증 n_val장에서 하나도 안 바뀔 확률이다 (영상을 독립 표본으로 근사).
    """
    first = next(iter(results.values()))
    n_val, n_test = split_size(first, "val"), split_size(first, "test")
    bins = {label: {"harmful": 0, "decision_accepted": 0, "expected_accepted": 0.0} for _, _, label in BINS}
    for rows in results.values():
        for g in gates(rows).values():
            if not g["harm"]:
                continue
            k = g["test_flips"]
            label = next(lab for lo, hi, lab in BINS if lo <= k <= hi)
            b = bins[label]
            b["harmful"] += 1
            b["decision_accepted"] += int(g["decision_gate"])
            b["expected_accepted"] += (1 - k / n_test) ** n_val
    return {"n_val": n_val, "n_test": n_test, "rule_of_three": 3 / n_val, "bins": bins}


def claims(per_model, totals):
    m, v = per_model.get("unet_mobilenetv2"), per_model.get("vmamba_cnn_seg")
    out = {}
    if m and m["encoder_only"] is not None and m["int8_flips"]:
        out["non_additive"] = m["encoder_only"] > m["int8_flips"][1]
    if v and v["ss2d_only"] is not None:
        cnn = [x for x in (v["encoder_only"], v["decoder_only"], v["no_ss2d"]) if x is not None]
        out["ss2d_least"] = bool(cnn) and v["ss2d_only"] < min(cnn)
    if totals["harmful"]:
        out["avg_blind"] = totals["average_accepted_harmful"] > totals["harmful"] / 2
        out["decision_catch"] = (totals["harmful"] - totals["decision_accepted_harmful"]) >= 0.9 * totals["harmful"]
    return out


def fmt_range(r):
    return "—" if not r else (f"{r[0]}" if r[0] == r[1] else f"{r[0]}–{r[1]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=3, action="append", metavar=("DATASET", "SEED", "RESULTS"), required=True)
    ap.add_argument("--json", help="요약을 JSON으로도 저장")
    args = ap.parse_args()

    runs = []
    for dataset, seed, path in args.run:
        results = json.load(open(path, encoding="utf-8"))
        st = analyse(results)
        by_model = {}
        for m in MODELS:
            if m in results:
                by_model[m] = model_row(results[m], [v for v in st["variants"] if v["model"] == m])
        totals = gate_totals(results)
        runs.append({"dataset": dataset, "seed": int(seed), "totals": totals, "models": by_model,
                     "severity": severity(results), "claims": claims(by_model, totals)})

    # 1) 게이트 합계
    print("## 게이트 (데이터셋 × 시드)\n")
    print("| Dataset | Seed | Variants | Harmful | Averaged gate accepted harmful | Decision gate accepted harmful | Decision gate false rejections |")
    print("|---|---|---|---|---|---|---|")
    for r in runs:
        t = r["totals"]
        print(f"| {r['dataset']} | {r['seed']} | {t['variants']} | {t['harmful']} | {t['average_accepted_harmful']} | "
              f"{t['decision_accepted_harmful']} | {t['decision_false_rejections']} of {t['not_harmful']} |")

    # 2) 모델별
    print("\n## 모델별 (시드마다)\n")
    print("| Dataset | Model | Seed | FP32 AP | All-INT8 flips | McNemar p<0.05 | RAMP flips | Encoder only | Decoder only | SS2D only | Normal-calib IoU Δ (pt) | Other calib IoU Δ (pt) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs:
        for m, row in r["models"].items():
            oth = row["other_calib_iou_change"]
            print(f"| {r['dataset']} | {NAMES[m]} | {r['seed']} | {row['fp32_ap']:.3f} | {fmt_range(row['int8_flips'])} | "
                  f"{row['int8_mcnemar_significant']} | {fmt_range(row['ramp_flips'])} | {row['encoder_only'] if row['encoder_only'] is not None else '—'} | "
                  f"{row['decoder_only'] if row['decoder_only'] is not None else '—'} | {row['ss2d_only'] if row['ss2d_only'] is not None else '—'} | "
                  f"{100 * row['normal_calib_iou_change']:+.1f} | {'—' if not oth else f'{100 * oth[0]:+.1f} to {100 * oth[1]:+.1f}'} |")

    # 3) FP32 AP 평균 ± 표준편차 (시드 간 학습 변동)
    print("\n## FP32 영상 AP, 시드 간 평균 ± 표준편차\n")
    for dataset in dict.fromkeys(r["dataset"] for r in runs):
        for m in MODELS:
            aps = [r["models"][m]["fp32_ap"] for r in runs if r["dataset"] == dataset and m in r["models"]]
            if aps:
                print(f"- {dataset} {NAMES[m]}: {mean(aps):.3f} ± {stdev(aps) if len(aps) > 1 else 0.0:.3f} (n={len(aps)}, 표본 표준편차)")

    # 4) 심각도별 판정 게이트 통과: 실제 vs 검증셋 크기로 기대되는 값
    print("\n## 판정 게이트가 통과시킨 해로운 변형, 테스트 판정 변화 수별 (실제 / 기대)\n")
    print("| Dataset | Seed | n_val | 3/n_val | " + " | ".join(f"{lab} flips" for _, _, lab in BINS) + " |")
    print("|---|---|---|---|" + "---|" * len(BINS))
    for r in runs:
        sv = r["severity"]
        cells = [f"{b['decision_accepted']}/{b['harmful']} (exp {b['expected_accepted']:.1f})"
                 for b in (sv["bins"][lab] for _, _, lab in BINS)]
        print(f"| {r['dataset']} | {r['seed']} | {sv['n_val']} | {100 * sv['rule_of_three']:.1f}% | " + " | ".join(cells) + " |")

    # 5) 주장 점검
    print("\n## 주장 점검 (시드마다 참이면 1)\n")
    keys = ["non_additive", "ss2d_least", "avg_blind", "decision_catch"]
    print("| Dataset | Seed | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for r in runs:
        print(f"| {r['dataset']} | {r['seed']} | " + " | ".join(
            "—" if k not in r["claims"] else str(int(r["claims"][k])) for k in keys) + " |")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(runs, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
