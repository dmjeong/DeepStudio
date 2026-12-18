"""실험 작업 폴더에서 저장소에 남길 작은 결과 파일만 모은다.

사용법:
    python collect_results.py <data> <work> <out> [--min-area 32]

    data  prepare_*.py가 만든 데이터 폴더 (split.json, app/masks/val, test/masks)
    work  pipeline.sh의 작업 폴더 (models/, results/)
    out   저장소 안 결과 폴더 (예: research/ptq_defect/results/visa)

모으는 것
    results.json · summary.md · stats.json   표·게이트·통계 (summarize.py, stats.py가 먼저 돌아 있어야 함)
    split.json                               분할 목록과 결함 면적 통계
    margin_<모델>.json                       뒤집힌 판정의 면적 여유 (margin.py)
    trained_<모델>.json · best_epoch_<모델>.txt  학습 설정과 Best 에폭
    sensitivity_<모델>_<RAMP>.json            RAMP 층별 민감도
    decisions_<모델>.csv                     변형 × 영상별 판정 (예측 마스크 npz는 커서 넣지 않음)
"""
import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np


def truth_labels(data):
    """(분할, 영상 이름) → 정답 마스크에 결함이 있으면 1."""
    truth = {}
    for split, folder in (("val", data / "app" / "masks" / "val"), ("test", data / "test" / "masks")):
        for p in folder.glob("*.png"):
            truth[(split, p.stem)] = int((cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0).any())
    return truth


def largest_area(packed, shape):
    """비트 압축된 예측 마스크에서 가장 큰 8-연결 덩어리 면적."""
    mask = np.unpackbits(packed)[:shape[0] * shape[1]].reshape(shape)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def write_decisions(model_dir, truth, path, min_area):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "split", "image", "defective", "decision", "largest_area", "max_defect_prob"])
        for npz in sorted((model_dir / "predictions").glob("*.npz")):
            d = np.load(npz)
            shape = tuple(d["shape"])
            for split in ("val", "test"):
                for name, packed, score in zip(d[f"{split}_names"], d[f"{split}_masks"], d[f"{split}_scores"]):
                    area = largest_area(packed, shape)
                    w.writerow([npz.stem, split, name, truth[(split, str(name))], int(area >= min_area),
                                area, round(float(score), 4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-area", type=int, default=32, help="분석과 같은 최소 결함 면적 (VisA는 8)")
    args = ap.parse_args()
    res, models, out = args.work / "results", args.work / "models", args.out
    out.mkdir(parents=True, exist_ok=True)

    for name in ("results.json", "summary.md", "stats.json"):
        if (res / name).is_file():
            shutil.copy(res / name, out / name)
    shutil.copy(args.data / "split.json", out / "split.json")

    truth = truth_labels(args.data)
    for model_dir in sorted(p for p in res.iterdir() if (p / "predictions").is_dir()):
        m = model_dir.name
        if (model_dir / "margin.json").is_file():
            shutil.copy(model_dir / "margin.json", out / f"margin_{m}.json")
        if (models / m / "trained.json").is_file():
            shutil.copy(models / m / "trained.json", out / f"trained_{m}.json")
        log = models / m / "train.log"
        if log.is_file():
            best = [line for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                    if "best_epoch_updated" in line]
            (out / f"best_epoch_{m}.txt").write_text((best[-1] + "\n") if best else "", encoding="utf-8")
        for ramp in sorted(model_dir.glob("ramp*/sensitivity.json")):
            shutil.copy(ramp, out / f"sensitivity_{m}_{ramp.parent.name}.json")
        write_decisions(model_dir, truth, out / f"decisions_{m}.csv", args.min_area)
        print(f"{m}: 모음", flush=True)


if __name__ == "__main__":
    main()
