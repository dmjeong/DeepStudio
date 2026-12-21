"""보정 방법 비교 정리: MinMax · Entropy · Percentile 로 만든 전부-INT8 모델의 판정 변화를 나란히 센다.

사용법 (research/ptq_defect 에서):
    python calib_compare.py --exp <실험 폴더> [--json results/seeds/calib_compare.json]

입력
    MinMax      : 저장소 results/…/results.json 의 int8_normal · int8_defect
    Entropy-128 : <실험>/<작업>/results_calib/results.json 의 int8ent_normal · int8ent_defect
                  (KL 이 한쪽 64단계 = 7비트 격자를 가정 — ORT 기본 양자화 칸 수)
    Entropy-맞춤: <실험>/<작업>/results_calib_m/results.json 의 int8entm_*  (KL 격자를 실제 uint8 격자에 맞춤)
    Percentile  : results_calib/results.json 의 int8pct_normal · int8pct_defect
    (모든 방법이 같은 FP32 모델 · 같은 보정 영상 16장 · 같은 검증/시험 영상)

방법 × 보정 조건마다 27개 모델(3 데이터셋 × 3 모델 × 3 시드)에서 센다
    테스트 판정 변화(중앙값·범위), 해로운 모델 수, McNemar p<0.05 수,
    판정 게이트 통과(k=0, k=2)와 그중 해로운 것, 평균 게이트(0.999) 통과, 테스트 IoU 변화(최악),
    활성 범위 상단 비(같은 모델·같은 보정의 MinMax 대비, 텐서 중앙값 — 1보다 작으면 큰 값을 잘라냄)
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
# 방법 이름 → (변형 이름 틀, 결과 폴더)
METHODS = {"MinMax": ("int8_{}", "results"), "Entropy-128": ("int8ent_{}", "results_calib"),
           "Entropy-맞춤": ("int8entm_{}", "results_calib_m"), "Percentile": ("int8pct_{}", "results_calib")}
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


def activation_tops(path):
    """활성값 QuantizeLinear 마다 uint8 로 나타낼 수 있는 가장 큰 값 (255 − 영점) × scale."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(path), load_external_data=False)
    init = {i.name: i for i in m.graph.initializer}
    tops = {}
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] not in init and len(n.input) > 2:
            s, z = init.get(n.input[1]), init.get(n.input[2])
            if s is not None and z is not None:
                s, z = numpy_helper.to_array(s), numpy_helper.to_array(z)
                if s.size == 1 and z.dtype.name == "uint8":
                    tops[n.input[0]] = (255 - int(z)) * float(s)
    return tops


def top_ratio(exp, work, model, folder, name, minmax_name):
    """같은 텐서끼리 상단 비(이 방법 / MinMax)의 중앙값. 모델 파일이 없으면 None."""
    a = exp / work / "results" / model / minmax_name / "model.onnx"
    b = exp / work / folder / model / name / "model.onnx"
    if not (a.is_file() and b.is_file()):
        return None
    ta, tb = activation_tops(a), activation_tops(b)
    common = [k for k in ta if k in tb and ta[k] > 0]
    return st.median(tb[k] / ta[k] for k in common) if common else None


def collect(exp):
    out = []                     # (dataset, seed, model, method, calib, stats)
    for ds, seed, res_dir, work in RUNS:
        loaded = {"results": json.load(open(HERE / res_dir / "results.json"))}
        for folder in ("results_calib", "results_calib_m"):
            path = exp / work / folder / "results.json"
            loaded[folder] = json.load(open(path)) if path.is_file() else {}
        for model in loaded["results"]:
            for method, (pattern, folder) in METHODS.items():
                rows = loaded[folder].get(model)
                if not rows:
                    continue
                g_all = gates(rows)
                for calib in CALIBS:
                    name = pattern.format(calib)
                    if name in rows:
                        stats = row_stats(rows, name, g_all[name])
                        stats["top_ratio"] = (1.0 if method == "MinMax" else
                                              top_ratio(exp, work, model, folder, name, f"int8_{calib}"))
                        out.append((ds, seed, model, method, calib, stats))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=HERE / "results/seeds/calib_compare.json")
    args = ap.parse_args()
    data = collect(args.exp)

    print("| 보정 방법 | 보정 조건 | 모델 수 | 테스트 판정 변화 (중앙값 [범위]) | 해로운 | McNemar p<0.05 | 판정 게이트 통과 k=0 (해로운) | k=2 (해로운) | 평균 게이트 통과 | 테스트 IoU 변화 최악 (pt) | 활성 범위 상단 비 (중앙값) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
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
            ratios = [s["top_ratio"] for s in sel if s["top_ratio"] is not None]
            ratio = st.median(ratios) if ratios else None
            summary[f"{method}|{calib}"] = {
                "models": len(sel), "flips_median": st.median(f), "flips_min": min(f), "flips_max": max(f),
                "harmful": sum(s["harm"] for s in sel), "mcnemar_sig": sum(s["mcnemar_p"] < 0.05 for s in sel),
                "pass_k0": len(k0), "pass_k0_harmful": sum(s["harm"] for s in k0),
                "pass_k2": len(k2), "pass_k2_harmful": sum(s["harm"] for s in k2),
                "average_gate": sum(s["average_gate"] for s in sel), "worst_iou_change": worst,
                "top_ratio_median": ratio}
            print(f"| {method} | {calib} | {len(sel)} | {st.median(f):.0f} [{min(f)}–{max(f)}] | "
                  f"{sum(s['harm'] for s in sel)} | {sum(s['mcnemar_p'] < 0.05 for s in sel)} | "
                  f"{len(k0)} ({sum(s['harm'] for s in k0)}) | {len(k2)} ({sum(s['harm'] for s in k2)}) | "
                  f"{sum(s['average_gate'] for s in sel)} | {100 * worst:+.1f} | "
                  f"{'–' if ratio is None else f'{ratio:.2f}'} |")

    # 같은 모델끼리 짝지어: Entropy/Percentile 이 MinMax 보다 판정을 덜 바꿨나
    print("\n같은 모델·같은 보정 영상에서 MinMax 대비 테스트 판정 변화 (적음 / 같음 / 많음)\n")
    key = lambda d: (d[0], d[1], d[2], d[4])  # noqa: E731
    base = {key(d): d[5]["flips"] for d in data if d[3] == "MinMax"}
    paired = {}
    for method in [m for m in METHODS if m != "MinMax"]:
        fewer = same = more = 0
        for d in data:
            if d[3] != method or key(d) not in base:
                continue
            delta = d[5]["flips"] - base[key(d)]
            fewer += delta < 0
            same += delta == 0
            more += delta > 0
        # 부호 검정: 차이가 난 짝 중 '적음'과 '많음'이 반반이라는 귀무가설 (같음은 뺀다)
        sign_p = binomtest(fewer, fewer + more, 0.5).pvalue if fewer + more else 1.0
        paired[method] = [fewer, same, more, sign_p]
        print(f"- {method}: {fewer} / {same} / {more}  (부호 검정 p = {sign_p:.3g})")

    # 데이터셋별 테스트 판정 변화 중앙값
    print("\n데이터셋별 테스트 판정 변화 중앙값 (정상 / 불량 보정)\n")
    print("| 데이터셋 | " + " | ".join(METHODS) + " |")
    print("|---|" + "---|" * len(METHODS))
    per_dataset = {}
    for ds in dict.fromkeys(r[0] for r in RUNS):
        cells = []
        for method in METHODS:
            pair = []
            for calib in CALIBS:
                f = [d[5]["flips"] for d in data if d[0] == ds and d[3] == method and d[4] == calib]
                pair.append(st.median(f) if f else None)
            per_dataset[f"{ds}|{method}"] = pair
            cells.append(" / ".join("–" if v is None else f"{v:.0f}" for v in pair))
        print(f"| {ds} | " + " | ".join(cells) + " |")

    # 정상 보정에서 마스크가 무너졌던 모델 (MVTec AD 시드 1 ResNet18)
    print("\nMVTec AD 시드 1 ResNet18, 정상 보정 테스트 IoU 변화 (pt):")
    collapse = {}
    for (ds, seed, model, method, calib, s) in data:
        if (ds, seed, model, calib) == ("MVTec AD", 1, "unet_resnet18", "normal"):
            collapse[method] = s["iou_change"]
            print(f"- {method}: {100 * s['iou_change']:+.1f}")

    args.json.write_text(json.dumps({"summary": summary, "paired_vs_minmax": paired, "per_dataset_flips": per_dataset,
                                     "mvtec_s1_r18_normal_iou": collapse,
                                     "rows": [list(d[:5]) + [d[5]] for d in data]}, indent=1, ensure_ascii=False,
                                    # numpy 정수·불리언(np.int64, np.bool_)은 json 이 못 쓰므로 파이썬 값으로 바꾼다
                                    default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                         encoding="utf-8")


if __name__ == "__main__":
    main()
