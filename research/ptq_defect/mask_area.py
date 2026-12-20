"""INT8 변형이 FP32 결함 마스크를 줄이는지(과소 분할) 늘리는지(과대 분할) 본다.

사용법:
    python mask_area.py <라벨>=<모델 결과 폴더> [...] [--variants int8_normal int8_defect]

<모델 결과 폴더> 는 run_ptq.py 가 만든 results/<model> 폴더다(predictions/<variant>.npz 를 읽는다).

FP32가 결함을 그린 테스트 영상만 대상으로 다음을 출력한다.

    FP32 마스크 ──┬── INT8 마스크 면적 / FP32 면적 (영상별 중앙값, 전체 합)
                  ├── FP32 마스크 유지율 = |FP32 ∩ INT8| / |FP32|
                  ├── FP32 양성 픽셀에서 확률 변화(0–255) 중앙값
                  └── 영상 점수 변화 중앙값  ← 판정은 이 점수로 하므로,
                                              마스크가 줄어도 점수가 버티면 판정은 그대로다
"""
import argparse

import numpy as np


def load(model_dir, variant):
    """predictions/<variant>.npz → (픽셀 마스크 bool[N, H*W], 확률 uint8[N, H*W], 영상 점수 float[N])"""
    z = np.load(f"{model_dir}/predictions/{variant}.npz")
    h, w = (int(x) for x in z["shape"])
    masks = np.unpackbits(z["test_masks"], axis=1)[:, : h * w].astype(bool)  # 비트 묶음 풀기
    prob = z["test_prob"].reshape(len(masks), -1)                            # 마스크와 같은 평탄화
    return masks, prob, z["test_scores"]


def compare(model_dir, variant):
    m0, p0, s0 = load(model_dir, "fp32")
    m1, p1, s1 = load(model_dir, variant)
    has = m0.sum(1) > 0                       # FP32가 결함을 그린 영상
    a0, a1 = m0[has].sum(1), m1[has].sum(1)
    inter = (m0[has] & m1[has]).sum(1)
    dprob = (p1[has].astype(int) - p0[has].astype(int))[m0[has]]  # FP32 양성 픽셀에서의 확률 변화
    return {
        "images": int(has.sum()),
        "area_ratio_median": float(np.median(a1 / a0)),
        "area_ratio_total": float(a1.sum() / a0.sum()),
        "fp32_mask_kept": float(inter.sum() / a0.sum()),
        "prob_change_median": float(np.median(dprob)),
        "score_change_median": float(np.median(s1[has] - s0[has])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="<라벨>=<모델 결과 폴더>")
    ap.add_argument("--variants", nargs="+", default=["int8_normal", "int8_defect"])
    args = ap.parse_args()
    print("| Run | Variant | Images | Area ratio (median) | Area ratio (total) | FP32 mask kept | Prob change (median, /255) | Score change (median) |")
    print("|---|---|---|---|---|---|---|---|")
    for item in args.runs:
        label, model_dir = item.split("=", 1)
        for v in args.variants:
            r = compare(model_dir, v)
            print(f"| {label} | {v} | {r['images']} | {r['area_ratio_median']:.2f} | {r['area_ratio_total']:.2f} | "
                  f"{r['fp32_mask_kept']:.2f} | {r['prob_change_median']:+.0f} | {r['score_change_median']:+.3f} |")


if __name__ == "__main__":
    main()
