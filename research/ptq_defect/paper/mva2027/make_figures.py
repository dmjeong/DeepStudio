"""MVA 2027 단편 논문용 그림 2장과 표 수치를 9개 실행(3 데이터셋 × 3 학습 시드) 결과에서 만든다.

사용법 (research/ptq_defect 에서):
    python paper/mva2027/make_figures.py [--exp <실험 폴더>]

    --exp 를 주면 마스크 예시 그림(fig_masks.pdf)도 만든다. 원본 영상과 영상별 예측(predictions/*.npz)은
    저장소에 없고 실험 폴더(예: scratchpad/exp)에만 있으므로 선택 사항이다.

출력 (paper/mva2027/):
    fig_gates.pdf   해로운 변환을, 테스트에서 바뀐 판정 수 구간별로 두 게이트가 얼마나 통과시켰나
    fig_parts.pdf   부분 INT8(인코더만 · 디코더만 · SS2D만)이 바꾼 판정 수, 데이터셋별 시드 평균과 범위
    fig_masks.pdf   (--exp) MVTec AD 시드 1 ResNet18: 정상 보정 INT8은 판정은 같은데 마스크가 줄어든 예
    numbers.json    본문 표·문장에 쓰는 수치 (손으로 옮기지 않도록 한곳에 모은다)

    results/…/results.json ──┬─ summarize.gates ── 게이트 통과 여부, 해로움, 테스트 판정 변화
                             └─ 변형별 test.decision_flips ── 부분 INT8 비교
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # research/ptq_defect
sys.path.insert(0, str(ROOT))
from summarize import gates  # noqa: E402

# (데이터셋, 시드, results.json) — 시드 0은 첫 실행, 1·2는 seeds/ 아래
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
# 테스트 판정 변화 수 구간 (0 = 영상 판정은 그대로인데 결함 성분을 잃은 경우)
BINS = [(0, 0, "0"), (1, 1, "1"), (2, 4, "2–4"), (5, 10 ** 9, "≥5")]

# 기본 팔레트 앞 세 칸(색약 검증됨) + 회색. 글자는 본문 잉크색, 막대 색은 정체성만 나타낸다.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, INK2 = "#c9c9c9", "#191919", "#666666"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",   # Times 모양 (MVA 본문 글꼴과 맞춤)
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,      # 글꼴을 PDF에 넣는다 (MVA 요구)
})


def load():
    return [(ds, s, json.load(open(ROOT / p))) for ds, s, p in RUNS]


def gate_bins(runs):
    """해로운 변환을 테스트 판정 변화 수로 묶고, 평균 게이트·판정 게이트 통과 수와 독립 가정 기대치를 센다."""
    out = {lab: {"harmful": 0, "average": 0, "decision": 0, "expected": 0.0} for *_, lab in BINS}
    for _, _, res in runs:
        first = next(iter(res.values()))["fp32"]
        n_val = first["val"]["tp_img"] + first["val"]["fp_img"] + first["val"]["fn_img"] + first["val"]["tn_img"]
        n_test = first["test"]["tp_img"] + first["test"]["fp_img"] + first["test"]["fn_img"] + first["test"]["tn_img"]
        for rows in res.values():
            for g in gates(rows).values():
                if not g["harm"]:
                    continue
                k = g["test_flips"]
                lab = next(lab for lo, hi, lab in BINS if lo <= k <= hi)
                b = out[lab]
                b["harmful"] += 1
                b["average"] += int(g["average_gate"])
                b["decision"] += int(g["decision_gate"])
                b["expected"] += (1 - k / n_test) ** n_val   # 검증 n_val장에서 하나도 안 바뀔 확률
    return out


def per_dataset_gates(runs):
    """데이터셋별(세 시드 합) 게이트 표."""
    t = {ds: {"variants": 0, "harmful": 0, "average": 0, "decision": 0, "harmless": 0, "false_reject": 0}
         for ds in DATASETS}
    for ds, _, res in runs:
        for rows in res.values():
            for g in gates(rows).values():
                d = t[ds]
                d["variants"] += 1
                if g["harm"]:
                    d["harmful"] += 1
                    d["average"] += int(g["average_gate"])
                    d["decision"] += int(g["decision_gate"])
                else:
                    d["harmless"] += 1
                    d["false_reject"] += int(not g["decision_gate"])
    return t


def part_flips(runs):
    """부분 INT8의 테스트 판정 변화. 정상 보정 범위를 쓰므로 비교 기준은 int8_normal(전체 INT8)."""
    parts = {"unet_mobilenetv2": [("int8_normal", "All"), ("scope_normal_encoder_only", "Enc."),
                                  ("scope_normal_decoder_only", "Dec.")],
             "vmamba_cnn_seg": [("int8_normal", "All"), ("scope_normal_encoder_only", "Enc."),
                                ("scope_normal_decoder_only", "Dec."), ("scope_normal_ss2d_only", "SS2D")]}
    out = {m: {ds: {lab: [] for _, lab in p} for ds in DATASETS} for m, p in parts.items()}
    for ds, _, res in runs:
        for m, p in parts.items():
            for var, lab in p:
                out[m][ds][lab].append(res[m][var]["test"]["decision_flips"])
    return parts, out


def fig_gates(bins, path):
    """구간마다 막대 셋: 해로운 변환 전체(회색), 평균 게이트 통과(주황), 판정 게이트 통과(파랑).
    검은 가로선은 '영상마다 독립'이라 가정할 때 판정 게이트가 통과시킬 기대 수."""
    labels = [lab for *_, lab in BINS]
    x = range(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    series = [("harmful", "Harmful conversions", GRAY, -w), ("average", "Passed averaged gate", ORANGE, 0),
              ("decision", "Passed decision gate", BLUE, w)]
    for key, name, color, dx in series:
        vals = [bins[lab][key] for lab in labels]
        ax.bar([i + dx for i in x], vals, width=w - 0.03, color=color, label=name, zorder=2)
        for i, v in zip(x, vals):          # 값이 곧 결과라 막대 위에 수를 적는다 (작은 글씨, 본문 잉크색)
            top = max(v, bins[labels[i]]["expected"]) if key == "decision" else v   # 기대선과 겹치지 않게
            ax.text(i + dx, top + 2, str(v), ha="center", va="bottom", fontsize=6.5, color=INK)
    exp = [bins[lab]["expected"] for lab in labels]
    ax.scatter([i + w for i in x], exp, marker="_", s=120, color=INK, linewidths=1.4, zorder=3,
               label="Decision gate, expected if images flip independently")
    ax.set_xticks(list(x), labels)
    ax.set_xlabel("Test decisions changed per conversion")
    ax.set_ylabel("Conversions")
    ax.set_ylim(0, 170)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6, zorder=0)
    handles, names = ax.get_legend_handles_labels()
    order = ["Harmful conversions", "Passed averaged gate", "Passed decision gate",
             "Decision gate, expected if images flip independently"]           # 막대 순서대로, 기대선은 마지막
    pick = [names.index(n) for n in order]
    ax.legend([handles[i] for i in pick], [names[i] for i in pick],
              frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2,
              handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


def fig_parts(parts, flips, path):
    """모델마다 한 칸. x = INT8로 바꾼 부분, 점 = 세 시드 평균, 수염 = 최소–최대. 데이터셋은 색과 모양으로 구분."""
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.65), gridspec_kw={"width_ratios": [3, 4]}, sharey=True)
    styles = {"KolektorSDD2": (BLUE, "o", -0.18), "VisA": (ORANGE, "s", 0.0), "MVTec AD": (AQUA, "^", 0.18)}
    titles = {"unet_mobilenetv2": "U-Net MobileNetV2", "vmamba_cnn_seg": "CNN + VSS"}
    for ax, m in zip(axes, parts):
        labs = [lab for _, lab in parts[m]]
        for ds in DATASETS:
            color, marker, dx = styles[ds]
            for i, lab in enumerate(labs):
                v = flips[m][ds][lab]
                mean = sum(v) / len(v)
                ax.errorbar(i + dx, mean, yerr=[[mean - min(v)], [max(v) - mean]], fmt=marker, ms=3.5,
                            color=color, ecolor=color, elinewidth=0.9, capsize=1.5,
                            label=ds if (m == "vmamba_cnn_seg" and i == 0) else None)
        ax.set_xticks(range(len(labs)), labs)
        ax.set_title(titles[m], fontsize=7.5, color=INK)
        ax.set_xlim(-0.5, len(labs) - 0.5)
        ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6, zorder=0)
    axes[0].set_ylabel("Test decisions changed")
    axes[1].legend(frameon=False, fontsize=6.2, loc="upper right", handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.2, w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


MASK_EXAMPLE = "bottle__broken_large__006"   # 유지율 0.35: 전체 픽셀 기준 유지율 0.36 과 비슷한 영상


def fig_masks(exp, path, name=MASK_EXAMPLE):
    """입력 + 정답 윤곽 | FP32 | INT8 정상 보정 | INT8 결함 보정. 마스크는 파랑 반투명, 정답 윤곽은 주황.
    각 칸 아래에 FP32 마스크를 몇 % 남겼는지와 영상 점수(판정에 쓰는 값)를 적는다."""
    import cv2
    import numpy as np
    pred = Path(exp) / "seeds/mvtec_s1/results/unet_resnet18/predictions"
    image = cv2.imread(str(Path(exp) / "mvtec_data/test/images" / f"{name}.png"), cv2.IMREAD_COLOR)[:, :, ::-1]
    truth = cv2.imread(str(Path(exp) / "mvtec_data/test/masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
    h, w = truth.shape
    masks, scores = {}, {}
    for v in ("fp32", "int8_normal", "int8_defect"):
        z = np.load(pred / f"{v}.npz")
        i = list(z["test_names"]).index(name)
        masks[v] = np.unpackbits(z["test_masks"][i])[: h * w].astype(bool).reshape(h, w)
        scores[v] = float(z["test_scores"][i])
    gray = np.repeat(cv2.cvtColor(image[:, :, ::-1], cv2.COLOR_BGR2GRAY)[:, :, None], 3, axis=2) / 255.0
    contours, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    blue = np.array([0x25, 0x7d, 0xe0]) / 255.0
    panels = [("Input, ground truth", None), ("FP32", "fp32"), ("INT8, normal calib.", "int8_normal"),
              ("INT8, defect calib.", "int8_defect")]
    fig, axes = plt.subplots(1, 4, figsize=(3.35, 1.12))
    for ax, (title, v) in zip(axes, panels):
        if v is None:
            ax.imshow(image)
        else:
            rgb = gray.copy()
            rgb[masks[v]] = 0.45 * rgb[masks[v]] + 0.55 * blue      # 예측 마스크를 파랑으로 덮는다
            ax.imshow(rgb)
            kept = (masks[v] & masks["fp32"]).sum() / masks["fp32"].sum()
            ax.set_xlabel(f"kept {kept:.0%}, score {scores[v]:.2f}", fontsize=6, color=INK, labelpad=1.5)
        for c in contours:                                             # 정답 윤곽
            ax.plot(c[:, 0, 0], c[:, 0, 1], color=ORANGE, linewidth=0.7)
        ax.set_title(title, fontsize=6.3, color=INK, pad=2)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(pad=0.15, w_pad=0.25)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    runs = load()
    bins = gate_bins(runs)
    table = per_dataset_gates(runs)
    parts, flips = part_flips(runs)
    fig_gates(bins, HERE / "fig_gates.pdf")
    fig_parts(parts, flips, HERE / "fig_parts.pdf")
    if "--exp" in sys.argv:                       # 영상과 예측이 있는 실험 폴더가 있을 때만
        fig_masks(sys.argv[sys.argv.index("--exp") + 1], HERE / "fig_masks.pdf")
    numbers = {"bins": bins, "gates_by_dataset": table, "part_flips": flips}
    (HERE / "numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"bins": bins, "gates_by_dataset": table}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
