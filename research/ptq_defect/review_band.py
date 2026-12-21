"""최소 면적 근처를 '재검사(보류) 구간'으로 돌리면, 판정 게이트가 놓친 해로운 변형을 몇 개 잡나.

사용법 (research/ptq_defect 에서):
    python review_band.py --exp <실험 폴더> [--json results/seeds/review_band.json]

배포 규칙 (INT8 모델의 출력만 보고 정한다):

    가장 큰 결함 덩어리 면적 L     A_min − w        A_min        A_min + w
    ────────────────────────────────┼───────────────┼────────────┼──────────────
          자동 '정상'                │ ◀──── 재검사(사람) ────▶   │  자동 '결함'
                                     max(1, A_min − w) ≤ L < A_min + w

해로운 영상 = INT8 이 FP32 보다 나빠진 테스트 영상
    · 결함 영상인데 FP32 는 찾고 INT8 은 놓침         (detection_lost)
    · 정상 영상인데 INT8 만 오검출                      (alarm_added)
    · FP32 가 찾은 정답 덩어리를 INT8 이 놓침            (영상 판정은 같아도 덩어리 수준 손해)
해로운 영상이 모두 재검사로 가면 그 변형은 '잡혔다'고 본다.
대가 = 재검사로 가는 테스트 영상 비율 (배포한 INT8 모델 기준).

판정 게이트가 통과시킨 해로운 변형(9개 실행에서 18개)은 예측 마스크와 정답에서 영상별로 다시 계산하고,
재검사 비율은 decisions_*.csv 의 영상별 가장 큰 덩어리 면적으로 모든 변형에 대해 센다.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_ptq import image_metrics  # noqa: E402
from summarize import gates  # noqa: E402

# (데이터셋, 시드, results.json, 결과 폴더(저장소), 작업 폴더(실험), 데이터 폴더(실험), 최소 면적)
RUNS = [("KolektorSDD2", 0, "results", "main", "ksdd2", 32),
        ("KolektorSDD2", 1, "results/seeds/ksdd2_s1", "seeds/ksdd2_s1", "ksdd2", 32),
        ("KolektorSDD2", 2, "results/seeds/ksdd2_s2", "seeds/ksdd2_s2", "ksdd2", 32),
        ("VisA", 0, "results/visa", "visa", "visa_data", 8),
        ("VisA", 1, "results/seeds/visa_s1", "seeds/visa_s1", "visa_data", 8),
        ("VisA", 2, "results/seeds/visa_s2", "seeds/visa_s2", "visa_data", 8),
        ("MVTec AD", 0, "results/mvtec", "mvtec", "mvtec_data", 32),
        ("MVTec AD", 1, "results/seeds/mvtec_s1", "seeds/mvtec_s1", "mvtec_data", 32),
        ("MVTec AD", 2, "results/seeds/mvtec_s2", "seeds/mvtec_s2", "mvtec_data", 32)]
WIDTHS = [2, 4, 8]


def band(area_min, w):
    return max(1, area_min - w), area_min + w      # [lo, hi)


def per_image(pred_file, names_truth, area_min):
    """테스트 영상마다 (판정, 찾은 정답 덩어리 수, 가장 큰 덩어리 면적)."""
    d = np.load(pred_file)
    shape = tuple(d["shape"])
    names, truth = names_truth
    if list(d["test_names"]) != names:
        raise ValueError(f"{pred_file}: 예측과 정답의 영상 순서가 다릅니다")
    out = []
    for packed, gt in zip(d["test_masks"], truth):
        pred = np.unpackbits(packed)[: shape[0] * shape[1]].reshape(shape)
        found, _, _, decision, _ = image_metrics(pred, gt, area_min)
        count, _, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
        largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0
        out.append((bool(decision), found, largest))
    return out


def load_truth(data):
    folder = data / "test" / "masks"
    names = sorted(p.stem for p in folder.glob("*.png"))
    return names, [cv2.imread(str(folder / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 0 for n in names]


def passes(rows, name, k):
    """판정 게이트(허용치 k): 검증에서 [바뀐 영상 판정 + 생기거나 사라진 덩어리] ≤ k."""
    val = rows[name]["val"]
    return val["decision_flips"] + val["components_added"] + val["components_removed"] <= k


def missed_conversions(exp, k=0):
    """판정 게이트(허용치 k)가 통과시킨 해로운 변형마다 해로운 영상과 그 영상의 INT8 가장 큰 덩어리 면적."""
    out = []
    for ds, seed, res_dir, work, data, area_min in RUNS:
        res = json.load(open(HERE / res_dir / "results.json"))
        truth = None
        for model, rows in res.items():
            for name, g in gates(rows).items():
                if not (g["harm"] and passes(rows, name, k)):
                    continue
                truth = truth or load_truth(exp / data)
                pred_dir = exp / work / "results" / model / "predictions"
                fp = per_image(pred_dir / "fp32.npz", truth, area_min)
                q = per_image(pred_dir / f"{name}.npz", truth, area_min)
                harmful = []
                for gt, (fd, ff, _), (qd, qf, ql) in zip(truth[1], fp, q):
                    positive = bool(gt.any())
                    kind = ("detection_lost" if positive and fd and not qd else
                            "alarm_added" if not positive and not fd and qd else
                            "component_lost" if qf < ff else None)
                    if kind:
                        harmful.append({"kind": kind, "int8_largest": ql})
                out.append({"dataset": ds, "seed": seed, "model": model, "variant": name,
                            "area_min": area_min, "harmful_images": harmful})
    return out


def review_rates(area_min_by_ds):
    """decisions_*.csv 의 테스트 영상별 가장 큰 덩어리 면적으로, 변형마다 재검사 비율을 센다."""
    rates = {}       # (dataset, kind, w) -> [비율, …]   kind: fp32 / all_int8 / other
    for ds, seed, res_dir, *_ in RUNS:
        lo_hi = {w: band(area_min_by_ds[ds], w) for w in WIDTHS}
        for path in sorted((HERE / res_dir).glob("decisions_*.csv")):
            per_variant = {}
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    if r["split"] == "test":
                        per_variant.setdefault(r["variant"], []).append(int(r["largest_area"]))
            for variant, areas in per_variant.items():
                kind = "fp32" if variant == "fp32" else "all_int8" if variant.startswith("int8_") else "other"
                a = np.array(areas)
                for w, (lo, hi) in lo_hi.items():
                    rates.setdefault((ds, kind, w), []).append(float(((a >= lo) & (a < hi)).mean()))
    return rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True, help="예측 npz 와 정답 마스크가 있는 실험 폴더")
    ap.add_argument("--k", type=int, default=0, help="판정 게이트 허용치 (0 = 덩어리 목록이 FP32 와 같아야 함)")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    if args.json is None:
        args.json = HERE / "results/seeds" / ("review_band.json" if args.k == 0 else f"review_band_k{args.k}.json")

    missed = missed_conversions(args.exp, args.k)
    print(f"판정 게이트(허용치 k = {args.k})가 통과시킨 해로운 변형: {len(missed)}개\n")
    print("| 데이터셋 | 시드 | 모델 | 변형 | 해로운 영상 (종류: INT8 가장 큰 덩어리 px) |")
    print("|---|---|---|---|---|")
    for m in missed:
        detail = ", ".join(f"{h['kind']}:{h['int8_largest']}" for h in m["harmful_images"])
        print(f"| {m['dataset']} | {m['seed']} | {m['model']} | {m['variant']} | {detail} |")

    summary = {}
    print("\n| 재검사 구간 | 잡힌 변형 (해로운 영상이 모두 재검사) | 잡힌 해로운 영상 | 데이터셋별 잡힌 변형 |")
    print("|---|---|---|---|")
    for w in WIDTHS:
        caught = images = total_images = 0
        per_ds = {}
        for m in missed:
            lo, hi = band(m["area_min"], w)
            hit = [lo <= h["int8_largest"] < hi for h in m["harmful_images"]]
            ok = all(hit) and len(hit) > 0
            caught += ok
            images += sum(hit)
            total_images += len(hit)
            d = per_ds.setdefault(m["dataset"], [0, 0])
            d[0] += ok
            d[1] += 1
        summary[w] = {"caught": caught, "missed": len(missed), "images_caught": images, "images": total_images,
                      "per_dataset": per_ds}
        print(f"| ±{w} px | {caught}/{len(missed)} | {images}/{total_images} | "
              + " · ".join(f"{k} {v[0]}/{v[1]}" for k, v in per_ds.items()) + " |")

    area_min_by_ds = {ds: a for ds, _, _, _, _, a in RUNS}
    rates = review_rates(area_min_by_ds)
    print("\n재검사로 가는 테스트 영상 비율 (변형마다 비율을 구해 평균, [최소–최대])\n")
    print("| 데이터셋 | 구간 | 재검사 범위 (px) | FP32 | 전부-INT8 | RAMP·부분 INT8 |")
    print("|---|---|---|---|---|---|")
    rate_out = {}
    for ds in ["KolektorSDD2", "VisA", "MVTec AD"]:
        for w in WIDTHS:
            lo, hi = band(area_min_by_ds[ds], w)
            cells = []
            for kind in ("fp32", "all_int8", "other"):
                v = rates[(ds, kind, w)]
                cells.append(f"{100 * np.mean(v):.1f}% [{100 * min(v):.1f}–{100 * max(v):.1f}]")
                rate_out[f"{ds}|{kind}|{w}"] = {"mean": float(np.mean(v)), "min": min(v), "max": max(v)}
            print(f"| {ds} | ±{w} | [{lo}, {hi}) | " + " | ".join(cells) + " |")

    args.json.write_text(json.dumps({"missed": missed, "summary": summary, "review_rates": rate_out},
                                    indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
