"""판정이 뒤집힌 영상은 FP32에서 결정 경계 근처였나? (RQ4 보충)

    영상마다 FP32의 '판정 여유'를 두 가지로 잰다
      확률 여유  결함 확률 최댓값이 0.5에서 얼마나 떨어져 있나   |max p - 0.5|
      면적 여유  가장 큰 예측 덩어리 면적이 최소 면적(기본 32px, 세 번째 인자)에서 얼마나 떨어져 있나 (배 단위, log2)
    → 뒤집힌 영상과 나머지 영상의 여유 분포를 비교한다.
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np

results, model = Path(sys.argv[1]), sys.argv[2]
min_area = int(sys.argv[3]) if len(sys.argv) > 3 else 32      # VisA(작은 결함)는 8
fp = np.load(results / model / "predictions" / "fp32.npz")
shape = tuple(fp["shape"])


def largest(packed):
    mask = np.unpackbits(packed)[:shape[0] * shape[1]].reshape(shape)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


areas = np.array([largest(m) for m in fp["test_masks"]])
prob_margin = np.abs(fp["test_scores"] - 0.5)
area_margin = np.abs(np.log2(np.maximum(areas, 1) / min_area))
decision = areas >= min_area
rows = {}
for f in sorted((results / model / "predictions").glob("*.npz")):
    if f.stem == "fp32":
        continue
    other = np.load(f)
    dec = np.array([largest(m) >= min_area for m in other["test_masks"]])
    flipped = dec != decision
    other_areas = np.array([largest(m) for m in other["test_masks"]])
    pairs = list(zip(areas[flipped].tolist(), other_areas[flipped].tolist()))
    # 경계 근처 = 두 모델의 가장 큰 덩어리가 모두 최소 면적의 2배 안 (16~64px): 면적 기준을 살짝 넘나든 경우
    near = sum(1 for a, b in pairs if max(a, b) < 2 * min_area)
    rows[f.stem] = {"flips": int(flipped.sum()), "flipped_largest_area_fp32_to_variant": pairs,
                    "near_threshold": near, "large_component": len(pairs) - near,
                    "flipped_area_margin_max": float(area_margin[flipped].max()) if flipped.any() else None,
                    "flipped_prob_margin_max": float(prob_margin[flipped].max()) if flipped.any() else None}
everyone = {"area_margin_median": float(np.median(area_margin)),
            "share_within_1_doubling": float((area_margin <= 1).mean()),
            "share_within_prob_0_2": float((prob_margin <= 0.2).mean())}
out = {"model": model, "all_images": everyone, "variants": rows}
(results / model / "margin.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
