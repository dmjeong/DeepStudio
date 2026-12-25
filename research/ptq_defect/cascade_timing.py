"""재판정의 실제 비용: INT8 과 FP32 를 한 프로세스에 함께 올리고, 같은 영상에서 INT8 → FP32 를 이어 돌려 시간을 잰다.

사용법 (research/ptq_defect 에서):
    python cascade_timing.py --exp <실험 폴더> [--images 20] [--repeats 5] > results/seeds/cascade_timing.md

    데이터셋(시드 0) × 모델마다, 1스레드로
      t_FP32      : FP32 만
      t_INT8      : 결함 보정 INT8 만
      t_재판정     : 같은 영상에 INT8 을 돌린 뒤 바로 FP32 (재판정 영상 한 장의 비용)
      메모리       : INT8 세션만 올렸을 때와 FP32 까지 함께 올렸을 때의 프로세스 RSS 증가

    재판정 영상은 t_INT8 + t_FP32 이 걸린다고 가정했는데(redecide.py), 실제로 이어 돌릴 때 캐시가 식거나
    스레드 풀이 바뀌어 더 걸리는지 확인한다. 전처리는 시간에 넣지 않는다 (table 1 의 지연과 같은 기준).
    모델 구조와 입력 크기가 같으면 시드와 무관하므로 시드 0 만 잰다. 측정 중 다른 무거운 작업이 없어야 한다.
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ptq  # noqa: E402  (gui/·python/ 를 sys.path 에 넣는다)

RUNS = [("KolektorSDD2", "main", "ksdd2"), ("VisA", "visa", "visa_data"), ("MVTec AD", "mvtec", "mvtec_data")]
MODELS = ["unet_resnet18", "unet_mobilenetv2", "vmamba_cnn_seg"]
LABEL = {"unet_resnet18": "U-Net ResNet18", "unet_mobilenetv2": "U-Net MobileNetV2", "vmamba_cnn_seg": "CNN + VSS"}


def rss_mb():
    """현재 프로세스의 상주 메모리 (MB, /proc 기준)."""
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return float("nan")


def run_once(session, config, tensor):
    output = (config.get("output_names") or [config["output_name"]])[0]
    started = time.perf_counter()
    session.run([output], {config["input_name"]: tensor})
    return 1000 * (time.perf_counter() - started)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--images", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--json", type=Path, default=HERE / "results/seeds/cascade_timing.json")
    args = ap.parse_args()
    from export.quantize_onnx import judgement_region, preprocess

    print("| 데이터셋 | 모델 | t_FP32 (ms) | t_INT8 (ms) | t_재판정 = INT8→FP32 (ms) | 재판정 / FP32 | "
          "가정 (t_INT8 + t_FP32) / FP32 | 메모리: INT8 → +FP32 (MB) |")
    print("|---|---|---|---|---|---|---|---|")
    rows = []
    for ds, work, data_name in RUNS:
        paths = sorted((args.exp / data_name / "test" / "images").glob("*.png"))[:args.images]
        for model in MODELS:
            base = rss_mb()
            c8, s8 = run_ptq._session(args.exp / work / "results" / model / "int8_defect" / "model.json", 1)
            tensors = [preprocess(c8, judgement_region(c8, cv2.imread(str(p), cv2.IMREAD_COLOR))) for p in paths]
            run_once(s8, c8, tensors[0])
            after8 = rss_mb()
            c32, s32 = run_ptq._session(args.exp / work / "models" / model / "fp32" / "model.json", 1)
            run_once(s32, c32, tensors[0])
            after32 = rss_mb()
            for _ in range(2):                                   # 데우기
                run_once(s8, c8, tensors[0])
                run_once(s32, c32, tensors[0])
            t32, t8, tc = [], [], []
            for _ in range(args.repeats):                        # 영상마다 세 가지를 번갈아 잰다
                for x in tensors:
                    t32.append(run_once(s32, c32, x))
                    t8.append(run_once(s8, c8, x))
                    started = time.perf_counter()
                    run_once(s8, c8, x)
                    run_once(s32, c32, x)
                    tc.append(1000 * (time.perf_counter() - started))
            m32, m8, mc = st.median(t32), st.median(t8), st.median(tc)
            row = {"dataset": ds, "model": model, "fp32_ms": m32, "int8_ms": m8, "cascade_ms": mc,
                   "cascade_over_fp32": mc / m32, "assumed_over_fp32": (m8 + m32) / m32,
                   "rss_int8_mb": after8 - base, "rss_fp32_added_mb": after32 - after8,
                   "images": len(tensors), "repeats": args.repeats}
            rows.append(row)
            print(f"| {ds} | {LABEL[model]} | {m32:.0f} | {m8:.0f} | {mc:.0f} | {mc / m32:.2f}× | "
                  f"{(m8 + m32) / m32:.2f}× | {after8 - base:.0f} → +{after32 - after8:.0f} |", flush=True)
            del s8, s32
    ratios = [r["cascade_over_fp32"] for r in rows]
    print(f"\n재판정 영상 한 장 = FP32 의 {min(ratios):.2f}–{max(ratios):.2f}배 (1스레드, 시드 0, 영상 {args.images}장 × {args.repeats}회 중앙값)")
    args.json.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
