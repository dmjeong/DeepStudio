"""합격 게이트 기준값을 바꿔 가며, 해로운 변형을 얼마나 통과시키고 무해한 변형을 얼마나 막는지 본다.

사용법 (research/ptq_defect 에서):
    python gate_sweep.py [--json results/seeds/gate_sweep.json] [--figure paper/mva2027/fig_gate_sweep.pdf]

9개 실행(3 데이터셋 × 학습 시드 3개)의 results.json 만 쓴다. 재학습·재변환 없음.

게이트 셋 (검증 영상으로 판단, '해로움'은 테스트 영상으로 판단 — summarize.gates 와 같은 정의):

    판정 게이트(기준 k)   검증에서  [바뀐 영상 판정 수 + 생기거나 사라진 결함 덩어리 수] ≤ k     (현재 k = 0)
    영상 판정만(기준 k)   검증에서  바뀐 영상 판정 수 ≤ k  (덩어리 변화는 보지 않음)
    평균 게이트(기준 τ)   검증 픽셀 일치율 ≥ τ  그리고  결함 IoU 하락 ≤ 1점                (현재 τ = 0.999)

기준값마다 셋을 센다:
    (a) 통과한 해로운 변형 / 해로운 변형     ← 낮을수록 안전
    (b) 막힌 무해한 변형 / 무해한 변형       ← 낮을수록 덜 보수적
    (c) 통과한 전부-INT8 모델 / 108          ← 속도를 다 얻는 후보가 몇 개 남나
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from summarize import gates  # noqa: E402

RUNS = [("KolektorSDD2", 0, "results/results.json"),
        ("KolektorSDD2", 1, "results/seeds/ksdd2_s1/results.json"),
        ("KolektorSDD2", 2, "results/seeds/ksdd2_s2/results.json"),
        ("VisA", 0, "results/visa/results.json"),
        ("VisA", 1, "results/seeds/visa_s1/results.json"),
        ("VisA", 2, "results/seeds/visa_s2/results.json"),
        ("MVTec AD", 0, "results/mvtec/results.json"),
        ("MVTec AD", 1, "results/seeds/mvtec_s1/results.json"),
        ("MVTec AD", 2, "results/seeds/mvtec_s2/results.json")]
DATASETS = ["KolektorSDD2", "VisA", "MVTec AD"]

DECISION_K = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100]
TRADEOFF_K = 2          # 해로운 통과와 무해한 차단이 같아지는 점 (둘 다 16%) — 원고는 k=0 을 기본으로, 이 점은 절충점으로만 표시
AVERAGE_TAU = [0.99, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999, 0.99995, 0.99996, 0.99997, 0.99998,
               0.99999, 1.0]


def variants():
    """변형 하나당 한 줄: 데이터셋, 시드, 모델, 이름, 검증 지표, 테스트 해로움."""
    rows = []
    for ds, seed, path in RUNS:
        res = json.load(open(HERE / path))
        for model, by_variant in res.items():
            fp_val = by_variant["fp32"]["val"]
            for name, g in gates(by_variant).items():
                val = by_variant[name]["val"]
                rows.append({
                    "dataset": ds, "seed": seed, "model": model, "variant": name,
                    "all_int8": name.startswith("int8_"),
                    "val_flips": val["decision_flips"],
                    "val_components": val["components_added"] + val["components_removed"],
                    "val_agreement": val["pixel_agreement"],
                    "val_iou_drop": fp_val["iou"] - val["iou"],
                    "harm": g["harm"],
                    "decision_gate_now": g["decision_gate"], "average_gate_now": g["average_gate"],
                })
    return rows


def count(rows, accept):
    """기준 하나에서 (a)(b)(c) 를 데이터셋별·전체로 센다."""
    out = {}
    for ds in DATASETS + ["All"]:
        sel = [r for r in rows if ds == "All" or r["dataset"] == ds]
        harmful = [r for r in sel if r["harm"]]
        harmless = [r for r in sel if not r["harm"]]
        all_int8 = [r for r in sel if r["all_int8"]]
        out[ds] = {
            "harmful": len(harmful), "harmful_accepted": sum(accept(r) for r in harmful),
            "harmless": len(harmless), "harmless_rejected": sum(not accept(r) for r in harmless),
            "all_int8": len(all_int8), "all_int8_accepted": sum(accept(r) for r in all_int8),
        }
    return out


def sweep(rows):
    families = {
        "decision": [(k, (lambda r, k=k: r["val_flips"] + r["val_components"] <= k)) for k in DECISION_K],
        "flips_only": [(k, (lambda r, k=k: r["val_flips"] <= k)) for k in DECISION_K],
        "average": [(t, (lambda r, t=t: r["val_agreement"] >= t and r["val_iou_drop"] <= 0.01)) for t in AVERAGE_TAU],
    }
    return {fam: [{"threshold": th, **count(rows, f)} for th, f in items] for fam, items in families.items()}


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "–"


def print_tables(result):
    names = {"decision": "판정 게이트: 검증 [판정 변화 + 덩어리 변화] ≤ k",
             "flips_only": "영상 판정만: 검증 판정 변화 ≤ k",
             "average": "평균 게이트: 픽셀 일치율 ≥ τ, IoU 하락 ≤ 1점"}
    for fam, points in result.items():
        print(f"\n## {names[fam]}\n")
        print("| 기준 | 통과한 해로운 (전체) | 막힌 무해한 (전체) | 통과한 전부-INT8 | 데이터셋별 해로운 통과 / 무해한 막힘 (KSDD2 · VisA · MVTec) |")
        print("|---|---|---|---|---|")
        for p in points:
            a = p["All"]
            per = " · ".join(f"{p[d]['harmful_accepted']}/{p[d]['harmful']}, {p[d]['harmless_rejected']}/{p[d]['harmless']}"
                             for d in DATASETS)
            print(f"| {p['threshold']} | {pct(a['harmful_accepted'], a['harmful'])} | "
                  f"{pct(a['harmless_rejected'], a['harmless'])} | {a['all_int8_accepted']}/{a['all_int8']} | {per} |")


def figure(result, path):
    """x = 막힌 무해한 변형 비율, y = 통과한 해로운 변형 비율. 왼쪽 아래일수록 좋다.
    게이트마다 기준값을 바꾼 점을 잇고, 현재 기준(k = 0, τ = 0.999)은 속이 찬 큰 점으로 표시한다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42})
    styles = {"decision": ("Decision gate, tolerance $k$", BLUE, "o", 0),
              "flips_only": ("Image decisions only, tolerance $k$", AQUA, "s", None),   # 현재 쓰는 기준이 아님
              "average": ("Averaged gate, agreement $\\geq\\tau$", ORANGE, "^", 0.999)}
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    for fam, (label, color, marker, now) in styles.items():
        pts = result[fam]
        x = [100 * p["All"]["harmless_rejected"] / p["All"]["harmless"] for p in pts]
        y = [100 * p["All"]["harmful_accepted"] / p["All"]["harmful"] for p in pts]
        ax.plot(x, y, color=color, linewidth=1.2, marker=marker, ms=3, label=label, zorder=2)
        for p, xi, yi in zip(pts, x, y):
            if p["threshold"] == now:          # 흔히 쓰는 기준 (판정 게이트 k = 0, 평균 게이트 τ = 0.999)
                ax.plot(xi, yi, marker=marker, ms=7, color=color, markeredgecolor=INK, zorder=3)
            if fam == "decision" and p["threshold"] == TRADEOFF_K:   # 두 오류율이 같아지는 절충점: 빈 원으로 표시
                ax.plot(xi, yi, marker="o", ms=10, markerfacecolor="none", markeredgecolor=INK,
                        markeredgewidth=1.0, zorder=4)
            # 몇 개 기준값만 글자로 단다. 판정 게이트의 k=2·k=3 은 곡선 아래 왼쪽(빈 곳)에, 나머지는 오른쪽 위에.
            # 평균 게이트의 τ=0.9998·0.9999 는 오른쪽 위, 나머지는 오른쪽 아래에 적어 서로 겹치지 않게 한다.
            if fam == "decision" and p["threshold"] in (0, 1, 2, 3, 5, 10):
                text = f"k={p['threshold']:g}" + (" (balanced)" if p["threshold"] == TRADEOFF_K else "")
                below_left = p["threshold"] in (2, 3)
                offset = (-3, -13) if p["threshold"] == 2 else (-7, -9)   # 긴 "k=2 (balanced)" 가 세로축에 닿지 않게
                ax.annotate(text, (xi, yi), textcoords="offset points",
                            xytext=offset if below_left else (6, 4),
                            ha="right" if below_left else "left", fontsize=6, color=INK)
            if fam == "average" and p["threshold"] in (0.999, 0.9998, 0.9999, 0.99995, 0.99998):
                up = p["threshold"] in (0.9998, 0.9999)
                ax.annotate(f"τ={p['threshold']:g}", (xi, yi), textcoords="offset points",
                            xytext=(5, 2) if up else (3, -9), fontsize=6, color=INK2, ha="left")
    ax.set_xlabel("Harmless conversions rejected (%)")
    ax.set_ylabel("Harmful conversions accepted (%)")
    ax.set_xlim(-2, 102); ax.set_ylim(-7, 102)   # 아래쪽 τ 글자가 축에 걸리지 않게
    ax.grid(True, color="#e6e6e6", linewidth=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=HERE / "results/seeds/gate_sweep.json")
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()
    rows = variants()
    result = sweep(rows)
    args.json.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print_tables(result)
    if args.figure:
        figure(result, args.figure)


if __name__ == "__main__":
    main()
