"""보정 방법 비교 정리: MinMax · Entropy · Percentile 로 만든 전부-INT8 모델의 판정 변화를 나란히 센다.

사용법 (research/ptq_defect 에서):
    python calib_compare.py --exp <실험 폴더> [--json results/seeds/calib_compare.json]

입력
    MinMax      : 저장소 results/…/results.json 의 int8_normal · int8_defect
    Entropy     : <실험>/<작업>/results_calib/results.json 의 int8ent_normal · int8ent_defect
    Percentile  : 같은 파일의 int8pct_normal · int8pct_defect
    (세 방법 모두 같은 FP32 모델 · 같은 보정 영상 16장 · 같은 검증/시험 영상)

방법 × 보정 조건마다 27개 모델(3 데이터셋 × 3 모델 × 3 시드)에서 센다
    테스트 판정 변화(중앙값·범위), 해로운 모델 수, McNemar p<0.05 수,
    판정 게이트 통과(k=0, k=2)와 그중 해로운 것, 평균 게이트(0.999) 통과, 테스트 IoU 변화(최악)
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from summarize import gates  # noqa: E402

RUNS = [("KolektorSDD2", 0, "results", "main"), ("KolektorSDD2", 1, "results/seeds/ksdd2_s1", "seeds/ksdd2_s1"),
        ("KolektorSDD2", 2, "results/seeds/ksdd2_s2", "seeds/ksdd2_s2"), ("VisA", 0, "results/visa", "visa"),
        ("VisA", 1, "results/seeds/visa_s1", "seeds/visa_s1"), ("VisA", 2, "results/seeds/visa_s2", "seeds/visa_s2"),
        ("MVTec AD", 0, "results/mvtec", "mvtec"), ("MVTec AD", 1, "results/seeds/mvtec_s1", "seeds/mvtec_s1"),
        ("MVTec AD", 2, "results/seeds/mvtec_s2", "seeds/mvtec_s2")]
METHODS = {"MinMax": "int8_{}", "Entropy": "int8ent_{}", "Percentile": "int8pct_{}"}
CALIBS = ["normal", "defect"]


def row_stats(rows, name, g):
    val, test, fp = rows[name]["val"], rows[name]["test"], rows["fp32"]["test"]
    worse = test["alarm_added"] + test["detection_lost"]
    better = test["alarm_removed"] + test["detection_gained"]
    s = val["decision_flips"] + val["components_added"] + val["components_removed"]
    return {"flips": test["decision_flips"], "harm": g["harm"],
            "mcnemar_p": binomtest(worse, worse + better, 0.5).pvalue if worse + better else 1.0,
            "pass_k0": s <= 0, "pass_k2": s <= 2, "average_gate": g["average_gate"],
            "iou_change": test["iou"] - fp["iou"]}


def collect(exp):
    out = []                     # (dataset, seed, model, method, calib, stats)
    for ds, seed, res_dir, work in RUNS:
        main = json.load(open(HERE / res_dir / "results.json"))
        calib_path = exp / work / "results_calib" / "results.json"
        other = json.load(open(calib_path)) if calib_path.is_file() else {}
        for model in main:
            sources = {"MinMax": main[model]}
            if model in other:
                sources["Entropy"] = sources["Percentile"] = other[model]
            for method, pattern in METHODS.items():
                if method not in sources:
                    continue
                rows = sources[method]
                g_all = gates(rows)
                for calib in CALIBS:
                    name = pattern.format(calib)
                    if name in rows:
                        out.append((ds, seed, model, method, calib, row_stats(rows, name, g_all[name])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=HERE / "results/seeds/calib_compare.json")
    args = ap.parse_args()
    data = collect(args.exp)

    print("| 보정 방법 | 보정 조건 | 모델 수 | 테스트 판정 변화 (중앙값 [범위]) | 해로운 | McNemar p<0.05 | 판정 게이트 통과 k=0 (해로운) | k=2 (해로운) | 평균 게이트 통과 | 테스트 IoU 변화 최악 (pt) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    summary = {}
    for method in METHODS:
        for calib in CALIBS:
            sel = [s for (*_, m, c, s) in data if m == method and c == calib]
            if not sel:
                continue
            f = [s["flips"] for s in sel]
            k0 = [s for s in sel if s["pass_k0"]]
            k2 = [s for s in sel if s["pass_k2"]]
            worst = min(s["iou_change"] for s in sel)
            summary[f"{method}|{calib}"] = {
                "models": len(sel), "flips_median": st.median(f), "flips_min": min(f), "flips_max": max(f),
                "harmful": sum(s["harm"] for s in sel), "mcnemar_sig": sum(s["mcnemar_p"] < 0.05 for s in sel),
                "pass_k0": len(k0), "pass_k0_harmful": sum(s["harm"] for s in k0),
                "pass_k2": len(k2), "pass_k2_harmful": sum(s["harm"] for s in k2),
                "average_gate": sum(s["average_gate"] for s in sel), "worst_iou_change": worst}
            print(f"| {method} | {calib} | {len(sel)} | {st.median(f):.0f} [{min(f)}–{max(f)}] | "
                  f"{sum(s['harm'] for s in sel)} | {sum(s['mcnemar_p'] < 0.05 for s in sel)} | "
                  f"{len(k0)} ({sum(s['harm'] for s in k0)}) | {len(k2)} ({sum(s['harm'] for s in k2)}) | "
                  f"{sum(s['average_gate'] for s in sel)} | {100 * worst:+.1f} |")

    # 같은 모델끼리 짝지어: Entropy/Percentile 이 MinMax 보다 판정을 덜 바꿨나
    print("\n같은 모델·같은 보정 영상에서 MinMax 대비 테스트 판정 변화 (적음 / 같음 / 많음)\n")
    key = lambda d: (d[0], d[1], d[2], d[4])  # noqa: E731
    base = {key(d): d[5]["flips"] for d in data if d[3] == "MinMax"}
    paired = {}
    for method in ("Entropy", "Percentile"):
        fewer = same = more = 0
        for d in data:
            if d[3] != method or key(d) not in base:
                continue
            delta = d[5]["flips"] - base[key(d)]
            fewer += delta < 0
            same += delta == 0
            more += delta > 0
        paired[method] = [fewer, same, more]
        print(f"- {method}: {fewer} / {same} / {more}")

    # 정상 보정에서 마스크가 무너졌던 모델 (MVTec AD 시드 1 ResNet18)
    print("\nMVTec AD 시드 1 ResNet18, 정상 보정 테스트 IoU 변화 (pt):")
    collapse = {}
    for (ds, seed, model, method, calib, s) in data:
        if (ds, seed, model, calib) == ("MVTec AD", 1, "unet_resnet18", "normal"):
            collapse[method] = s["iou_change"]
            print(f"- {method}: {100 * s['iou_change']:+.1f}")

    args.json.write_text(json.dumps({"summary": summary, "paired_vs_minmax": paired, "mvtec_s1_r18_normal_iou": collapse,
                                     "rows": [list(d[:5]) + [d[5]] for d in data]}, indent=1, ensure_ascii=False),
                         encoding="utf-8")


if __name__ == "__main__":
    main()
