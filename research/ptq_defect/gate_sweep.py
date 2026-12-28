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


def _segment_hits_box(p, q, box):
    """선분 pq 가 상자(x0, y0, x1, y1)와 만나는가 (Liang–Barsky 클리핑)."""
    (x0, y0, x1, y1) = box
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pk == 0:
            if qk < 0:
                return False
        else:
            t = qk / pk
            if pk < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def _circle_hits_box(c, r, box):
    (x0, y0, x1, y1) = box
    nx, ny = min(max(c[0], x0), x1), min(max(c[1], y0), y1)
    return (nx - c[0]) ** 2 + (ny - c[1]) ** 2 < r * r


def _place_labels(fig, ax, labels, polylines, markers, legend, ink):
    """라벨마다 후보 자리를 차례로 시험해, 렌더링한 글자 상자가 곡선 선분 · 표식 · 축 · 범례 · 다른 라벨(과 그 지시선)과
    겹치지 않는 첫 자리에 둔다. 가까운 자리가 모두 막히면 더 먼 빈 곳에 두고 가는 회색 지시선으로 점과 잇는다.

        labels   : [(글자, (x, y) 데이터 좌표, 색, 선호 방향 목록)]   방향 = 'E','NE','N','NW','W','SW','S','SE'
        polylines: [[(x, y), ...]]  데이터 좌표의 곡선들 (선분마다 검사)
        markers  : [((x, y), 지름 pt)]  데이터 좌표의 표식들
    돌려주는 값: 겹침 검사 결과 [(글자, 겹친 것 목록)] — 비어 있어야 한다."""
    import matplotlib.text as mtext
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0                                       # 1pt 의 화소 수
    to_disp = ax.transData.transform
    segs = [(to_disp(a), to_disp(b)) for line in polylines for a, b in zip(line[:-1], line[1:])]
    marks = [(to_disp(c), d / 2 * px + 1.0 * px) for c, d in markers]
    frame = ax.get_window_extent(renderer)
    keep_out = [legend.get_window_extent(renderer)]
    units = {"E": (1, 0), "NE": (0.75, 0.66), "N": (0, 1), "NW": (-0.75, 0.66), "W": (-1, 0),
             "SW": (-0.75, -0.66), "S": (0, -1), "SE": (0.75, -0.66)}
    placed = []                                               # (상자, 지시선 선분 또는 None, 글자)

    def problems(box, leader, own_xy):
        found = []
        x0, y0, x1, y1 = box
        if x0 < frame.x0 + 2 * px or y0 < frame.y0 + 2 * px or x1 > frame.x1 or y1 > frame.y1:
            found.append("axes")
        for b in keep_out:
            if not (x1 < b.x0 or x0 > b.x1 or y1 < b.y0 or y0 > b.y1):
                found.append("legend")
        if any(_segment_hits_box(a, b, box) for a, b in segs):
            found.append("curve")
        if any(_circle_hits_box(c, r, box) for c, r in marks):
            found.append("marker")
        for other, other_leader, text in placed:
            ox0, oy0, ox1, oy1 = other
            if not (x1 < ox0 or x0 > ox1 or y1 < oy0 or y0 > oy1):
                found.append(f"label {text}")
            if other_leader and _segment_hits_box(*other_leader, box):
                found.append(f"leader of {text}")
            if leader and _segment_hits_box(*leader, other):
                found.append(f"leader crosses {text}")
        return found

    report = []
    for text, xy, color, prefer in labels:
        order = prefer + [d for d in units if d not in prefer]
        chosen = None
        for dist in (4, 7, 11, 16, 22, 30, 40):                # pt
            for d in order:
                ux, uy = units[d]
                ha = "left" if ux > 0.3 else "right" if ux < -0.3 else "center"
                va = "bottom" if uy > 0.3 else "top" if uy < -0.3 else "center"
                ann = ax.annotate(text, xy, xytext=(ux * dist, uy * dist), textcoords="offset points",
                                  ha=ha, va=va, fontsize=6, color=color, zorder=6)
                ann.update_positions(renderer)                 # 오프셋을 반영한 뒤에 글자 상자만 잰다 (지시선 제외)
                ext = mtext.Text.get_window_extent(ann, renderer).padded(1.0 * px)
                box = (ext.x0, ext.y0, ext.x1, ext.y1)
                leader = None
                if dist >= 11:                                 # 멀리 둔 글자는 점과 지시선으로 잇는다
                    cx, cy = to_disp(xy)
                    leader = ((cx, cy), (min(max(cx, box[0]), box[2]), min(max(cy, box[1]), box[3])))
                if not problems(box, leader, xy):
                    if leader:
                        ann.remove()
                        ann = ax.annotate(text, xy, xytext=(ux * dist, uy * dist), textcoords="offset points",
                                          ha=ha, va=va, fontsize=6, color=color, zorder=6,
                                          arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.45,
                                                          shrinkA=0.5, shrinkB=2.5))
                    chosen = (box, leader)
                    break
                ann.remove()
            if chosen:
                break
        if chosen is None:                                     # 자리가 없으면 오른쪽에 두고, 아래 검사에서 드러나게 한다
            ann = ax.annotate(text, xy, xytext=(5, 0), textcoords="offset points", fontsize=6, color=color)
            ann.update_positions(renderer)
            ext = mtext.Text.get_window_extent(ann, renderer)
            chosen = ((ext.x0, ext.y0, ext.x1, ext.y1), None)
        placed.append((chosen[0], chosen[1], text))
    # 최종 검사: 모든 라벨을 다른 모든 것과 다시 대조한다
    final = list(placed)
    for i, (box, leader, text) in enumerate(final):
        placed = [p for j, p in enumerate(final) if j != i]
        report.append((text, problems(box, None, None)))
    return report


def figure(result, path):
    """x = 막힌 무해한 변형 비율, y = 통과한 해로운 변형 비율. 왼쪽 아래일수록 좋다.
    게이트마다 기준값을 바꾼 점을 잇고, 현재 기준(k = 0, τ = 0.999)은 속이 찬 큰 점으로 표시한다.
    라벨은 _place_labels 가 곡선 · 표식 · 축 · 범례 · 다른 라벨과 겹치지 않는 자리를 찾아 둔다."""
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
    polylines, markers, labels = [], [], []
    for fam, (label, color, marker, now) in styles.items():
        pts = result[fam]
        x = [100 * p["All"]["harmless_rejected"] / p["All"]["harmless"] for p in pts]
        y = [100 * p["All"]["harmful_accepted"] / p["All"]["harmful"] for p in pts]
        ax.plot(x, y, color=color, linewidth=1.2, marker=marker, ms=3, label=label, zorder=2)
        polylines.append(list(zip(x, y)))
        markers += [((xi, yi), 3) for xi, yi in zip(x, y)]
        for p, xi, yi in zip(pts, x, y):
            if p["threshold"] == now:          # 흔히 쓰는 기준 (판정 게이트 k = 0, 평균 게이트 τ = 0.999)
                ax.plot(xi, yi, marker=marker, ms=7, color=color, markeredgecolor=INK, zorder=3)
                markers.append(((xi, yi), 7))
            if fam == "decision" and p["threshold"] == TRADEOFF_K:   # 두 오류율이 같아지는 절충점: 빈 원으로 표시
                ax.plot(xi, yi, marker="o", ms=10, markerfacecolor="none", markeredgecolor=INK,
                        markeredgewidth=1.0, zorder=4)
                markers.append(((xi, yi), 10))
            # 몇 개 기준값만 글자로 단다. 먼저 시험할 방향을 점마다 정한다 (두 곡선이 붙어 달리는 k=0~1 · τ=0.99995
            # 근처는 k 는 위로, τ 는 아래로 나눠 둔다). 막히면 _place_labels 가 다른 방향 · 더 먼 자리를 찾는다.
            if fam == "decision" and p["threshold"] in (0, 1, 2, 3, 5, 10):
                text = f"k={p['threshold']:g}" + (" (balanced)" if p["threshold"] == TRADEOFF_K else "")
                prefer = {0: ["NE", "N", "E"], 1: ["N", "NE", "NW"], 2: ["SW", "S", "W"], 3: ["SW", "W", "S"],
                          5: ["W", "SW", "E", "NE"], 10: ["W", "SW", "E", "NE"]}[p["threshold"]]
                labels.append((text, (xi, yi), INK, prefer))
            if fam == "average" and p["threshold"] in (0.999, 0.9998, 0.9999, 0.99995, 0.99998):
                prefer = {0.999: ["E", "NE", "SE"], 0.9998: ["E", "NE", "SE"], 0.9999: ["NE", "E", "N"],
                          0.99995: ["SE", "S", "E"], 0.99998: ["NE", "SE", "E"]}[p["threshold"]]
                labels.append((f"τ={p['threshold']:g}", (xi, yi), INK2, prefer))
    ax.set_xlabel("Harmless conversions rejected (%)")
    ax.set_ylabel("Harmful conversions accepted (%)")
    ax.set_xlim(-2, 102); ax.set_ylim(-7, 102)   # 아래쪽 τ 글자가 축에 걸리지 않게
    ax.grid(True, color="#e6e6e6", linewidth=0.6, zorder=0)
    legend = ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig.tight_layout(pad=0.2)
    report = _place_labels(fig, ax, labels, polylines, markers, legend, INK)
    bad = [(t, p) for t, p in report if p]
    print(f"label check: {len(report)} labels, {len(bad)} with overlaps {bad}", file=sys.stderr)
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
