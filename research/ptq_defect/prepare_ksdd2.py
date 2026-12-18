"""KolektorSDD2 → 앱 형식 데이터 + 시험셋 + 보정 이미지 폴더 (RQ1 조건별).

    입력  KolektorSDD2/{train,test}/<id>.png, <id>_GT.png   (영상 약 640×230 BGR, 정답 0/255)
    출력  <out>/app/{images,masks}/{train,val}/   앱 학습용 (정답 0 배경, 1 결함)
          <out>/test/{images,masks}/             KolektorSDD2 공식 시험셋 전체
          <out>/calib/<조건>/                    보정 이미지 16장씩 (학습 분할에서만 뽑음, 검증·시험과 겹치지 않음)
          <out>/split.json                       어느 파일이 어디로 갔는지 (재현용)

    크기 맞추기: 영상 세로가 630~650으로 조금씩 달라 앱의 '원본 크기 학습'(한 크기)을 쓰려면 통일이 필요하다.
    축소하지 않고 가운데 기준으로 잘라내거나(최대 몇 줄) 가장자리를 복제해 640×232로 맞춘다 → 결함 해상도 유지.

    보정 조건 (RQ1)
      normal   정상 16장                 ← 현장에서 흔한 선택 (양품 사진이 많다)
      natural  결함 2 + 정상 14 (학습 분할의 결함 비율 약 10%)
      balanced 결함 8 + 정상 8
      defect   결함 16장
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import cv2
import numpy as np

HEIGHT, WIDTH = 640, 232


def fit(array, interpolation_free=True):
    """가운데 기준으로 잘라내거나 복제로 채워 HEIGHT×WIDTH (축소·확대 없음)."""
    h, w = array.shape[:2]
    top = max(0, (h - HEIGHT) // 2)
    left = max(0, (w - WIDTH) // 2)
    array = array[top:top + HEIGHT, left:left + WIDTH]
    h, w = array.shape[:2]
    pad_y, pad_x = HEIGHT - h, WIDTH - w
    if pad_y or pad_x:
        array = cv2.copyMakeBorder(array, pad_y // 2, pad_y - pad_y // 2, pad_x // 2, pad_x - pad_x // 2,
                                   cv2.BORDER_REPLICATE)
    return array


def load(folder, stem):
    image = cv2.imread(str(folder / f"{stem}.png"), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(folder / f"{stem}_GT.png"), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        return None
    return fit(image), (fit(mask) > 127).astype(np.uint8)


def write(root, split, stem, image, mask):
    for kind, array in (("images", image), ("masks", mask)):
        (root / kind / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / kind / split / f"{stem}.png"), array)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="KolektorSDD2 폴더 (train/, test/)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--negatives", type=int, default=600, help="학습·검증에 쓸 정상 영상 수 (CPU 학습 시간 때문)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    train_dir, test_dir = args.source / "train", args.source / "test"
    stems = sorted(p.stem for p in train_dir.glob("*.png") if not p.stem.endswith("_GT"))
    positive, negative = [], []
    for stem in stems:
        loaded = load(train_dir, stem)
        if loaded is None:
            continue
        (positive if loaded[1].any() else negative).append(stem)
    rng.shuffle(positive)
    rng.shuffle(negative)
    negative = negative[:args.negatives + 64]          # 64장은 보정 전용 정상 영상 여유분

    def split(items):
        cut = int(round(len(items) * args.val_fraction))
        return items[cut:], items[:cut]

    pos_train, pos_val = split(positive)
    neg_pool, extra = negative[:args.negatives], negative[args.negatives:]
    neg_train, neg_val = split(neg_pool)
    app = args.out / "app"
    for split_name, items in (("train", pos_train + neg_train), ("val", pos_val + neg_val)):
        for stem in items:
            image, mask = load(train_dir, stem)
            write(app, split_name, stem, image, mask)

    test_stems = sorted(p.stem for p in test_dir.glob("*.png") if not p.stem.endswith("_GT"))
    test_pos = 0
    for stem in test_stems:
        loaded = load(test_dir, stem)
        if loaded is None:
            continue
        write(args.out / "test", "", stem, *loaded)
        test_pos += int(loaded[1].any())

    # 보정 폴더: 학습 분할에서만 (검증은 판정 일치 게이트, 시험은 보고용으로 남겨 둔다)
    normals = neg_train + extra
    rng.shuffle(normals)
    defects = list(pos_train)
    rng.shuffle(defects)
    conditions = {"normal": ([], normals[:16]), "natural": (defects[:2], normals[16:30]),
                  "balanced": (defects[2:10], normals[30:38]), "defect": (defects[10:26], [])}
    for name, (bad, good) in conditions.items():
        folder = args.out / "calib" / name
        folder.mkdir(parents=True, exist_ok=True)
        mask_folder = args.out / "calib_masks" / name
        mask_folder.mkdir(parents=True, exist_ok=True)
        for stem in bad + good:
            image, mask = load(train_dir, stem)
            cv2.imwrite(str(folder / f"{stem}.png"), image)
            cv2.imwrite(str(mask_folder / f"{stem}.png"), mask)
    summary = {"size": [WIDTH, HEIGHT], "train": {"positive": len(pos_train), "negative": len(neg_train)},
               "val": {"positive": len(pos_val), "negative": len(neg_val)},
               "test": {"images": len(test_stems), "positive": test_pos},
               "calibration": {k: {"defect": len(v[0]), "normal": len(v[1])} for k, v in conditions.items()},
               "files": {"train": pos_train + neg_train, "val": pos_val + neg_val,
                         **{f"calib_{k}": v[0] + v[1] for k, v in conditions.items()}}}
    (args.out / "split.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
