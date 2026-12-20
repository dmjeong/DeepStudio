"""VisA · MVTec AD → 지도 학습 분할(결함 영상도 학습에 씀) + 시험셋 + 보정 조건 4가지 (prepare_ksdd2.py와 같은 출력 형식).

    두 데이터셋은 원래 '이상 탐지'용이라 학습 분할에 정상 영상만 있다. 분할 모델을 지도 학습하려면
    결함 영상(정답 마스크 있음)을 카테고리마다 학습 50% · 검증 15% · 시험 35%로 다시 나눈다.
    정상 영상은 카테고리마다 학습 25장 · 검증 10장 · 시험 35장을 뽑는다. 결함 종류는 하나('defect')로 합친다.

    크기: 카테고리마다 해상도가 달라(700~1562px) 한 크기로 맞춘다. 비율을 지키며 WIDTH×HEIGHT 안에 축소하고
    남는 곳은 가장자리 복제로 채운다(마스크는 0). 마스크는 면적 평균 축소 후 25% 이상 덮인 픽셀을 결함으로 둔다
    → 축소로 작은 결함이 사라지지 않게.

    출력  <out>/app/{images,masks}/{train,val}/   <out>/test/{images,masks}/   <out>/calib/<조건>/  <out>/calib_masks/<조건>/
          <out>/split.json   (KolektorSDD2와 같은 이름이라 train_models.py · run_ptq.py를 그대로 쓴다)

    파일 이름: <카테고리>__<원본 분할>-<종류>__<원래 이름>  (예: bottle__test-good__016)
    MVTec AD는 train/good/016.png 와 test/good/016.png 처럼 원본 분할만 다른 같은 이름이 있어,
    원본 분할을 이름에 넣지 않으면 같은 폴더에 쓸 때 서로 덮어쓴다.
    --legacy-names 는 2026-12 실험 때의 이름(<카테고리>__<종류>__<원래 이름>)을 그대로 써서 그 결과를 재현한다.
    이 이름으로는 MVTec AD 정상 영상 18장이 덮어써져 학습 999 · 검증 338 · 시험 953장만 남는다(split.json 목록은 1003 · 341 · 964).
    분할 사이에는 섞이지 않는다(학습 · 검증 · 시험 폴더가 따로라 같은 폴더 안에서만 덮어쓴다). VisA는 겹치는 이름이 없다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import cv2
import numpy as np


def visa_items(root):
    """VisA: <cat>/Data/Images/{Normal,Anomaly}/*.JPG, <cat>/Data/Masks/Anomaly/*.png → (카테고리, 이미지, 마스크|None)."""
    for category in sorted(p for p in root.iterdir() if (p / "Data" / "Images").is_dir()):
        for image in sorted((category / "Data" / "Images" / "Normal").glob("*")):
            yield category.name, image, None
        for image in sorted((category / "Data" / "Images" / "Anomaly").glob("*")):
            mask = category / "Data" / "Masks" / "Anomaly" / (image.stem + ".png")
            yield category.name, image, mask if mask.is_file() else None


def mvtec_items(root):
    """MVTec AD: <cat>/train/good, <cat>/test/<종류>/*.png, <cat>/ground_truth/<종류>/<이름>_mask.png."""
    for category in sorted(p for p in root.iterdir() if (p / "train" / "good").is_dir()):
        for image in sorted((category / "train" / "good").glob("*.png")) + sorted((category / "test" / "good").glob("*.png")):
            yield category.name, image, None
        for kind in sorted(p for p in (category / "test").iterdir() if p.is_dir() and p.name != "good"):
            for image in sorted(kind.glob("*.png")):
                mask = category / "ground_truth" / kind.name / f"{image.stem}_mask.png"
                yield category.name, image, mask if mask.is_file() else None


def fit(image, mask, width, height):
    """비율 유지 축소 + 가장자리 복제 채움. 마스크는 면적 평균 축소 후 25% 이상 덮인 픽셀."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    top, left = (height - nh) // 2, (width - nw) // 2
    out = cv2.copyMakeBorder(small, top, height - nh - top, left, width - nw - left, cv2.BORDER_REPLICATE)
    label = np.zeros((height, width), np.uint8)
    if mask is not None:
        cover = cv2.resize((mask > 0).astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
        label[top:top + nh, left:left + nw] = (cover >= 0.25).astype(np.uint8)
    return out, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["visa", "mvtec"])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--legacy-names", action="store_true",
                        help="원본 분할을 이름에 넣지 않는 예전 이름(2026-12 결과 재현용, MVTec AD에서 정상 18장이 덮어써짐)")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    items = list((visa_items if args.dataset == "visa" else mvtec_items)(args.source))
    by_category = {}
    for category, image, mask in items:
        by_category.setdefault(category, {"normal": [], "defect": []})["defect" if mask else "normal"].append((image, mask))

    split = {"train": [], "val": [], "test": []}
    for category, groups in sorted(by_category.items()):
        defects, normals = groups["defect"], groups["normal"]
        rng.shuffle(defects)
        rng.shuffle(normals)
        n = len(defects)
        a, b = round(n * 0.5), round(n * 0.65)
        split["train"] += [(category, *x) for x in defects[:a]]
        split["val"] += [(category, *x) for x in defects[a:b]]
        split["test"] += [(category, *x) for x in defects[b:]]
        split["train"] += [(category, *x) for x in normals[:25]]
        split["val"] += [(category, *x) for x in normals[25:35]]
        split["test"] += [(category, *x) for x in normals[35:70]]
        groups["calib_normals"] = normals[70:80]       # 보정 전용 정상 (학습·검증·시험과 겹치지 않음)

    def write(folder_images, folder_masks, name, image_path, mask_path):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path else None
        out, label = fit(image, mask, args.width, args.height)
        folder_images.mkdir(parents=True, exist_ok=True)
        folder_masks.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder_images / f"{name}.png"), out)
        cv2.imwrite(str(folder_masks / f"{name}.png"), label)
        return int(label.sum())

    def stem(category, image_path):
        """출력 파일 이름. 원본 분할(train/test)까지 넣어야 MVTec AD의 train/good/016 과 test/good/016 이 갈린다."""
        if args.legacy_names:
            return f"{category}__{image_path.parent.name}__{image_path.stem}"
        return f"{category}__{image_path.parent.parent.name}-{image_path.parent.name}__{image_path.stem}"

    areas, counts = [], {}
    for part, rows in split.items():
        for category, image_path, mask_path in rows:
            name = stem(category, image_path)
            if part == "test":
                area = write(args.out / "test" / "images", args.out / "test" / "masks", name, image_path, mask_path)
            else:
                area = write(args.out / "app" / "images" / part, args.out / "app" / "masks" / part, name, image_path, mask_path)
            key = (part, "defect" if mask_path else "normal")
            counts[key] = counts.get(key, 0) + 1
            if mask_path and part == "train":
                count, _, stats, _ = cv2.connectedComponentsWithStats(
                    cv2.imread(str(args.out / "app" / "masks" / part / f"{name}.png"), 0), connectivity=8)
                areas += list(stats[1:, cv2.CC_STAT_AREA])

    # 보정 조건: 학습 분할의 결함 영상 + 보정 전용 정상 영상, 카테고리를 돌아가며 고른다
    train_defects = [r for r in split["train"] if r[2]]
    rng.shuffle(train_defects)
    pool = [(c, *x) for c, g in sorted(by_category.items()) for x in g["calib_normals"]]
    rng.shuffle(pool)
    conditions = {"normal": ([], pool[:16]), "natural": (train_defects[:2], pool[16:30]),
                  "balanced": (train_defects[2:10], pool[30:38]), "defect": (train_defects[10:26], [])}
    for name, (bad, good) in conditions.items():
        for category, image_path, mask_path in bad + good:
            write(args.out / "calib" / name, args.out / "calib_masks" / name, stem(category, image_path), image_path, mask_path)

    a = np.array(areas)
    summary = {"dataset": args.dataset, "size": [args.width, args.height], "categories": sorted(by_category),
               "counts": {f"{k[0]}_{k[1]}": v for k, v in sorted(counts.items())},
               "defect_component_area_px": {"p10": float(np.percentile(a, 10)), "median": float(np.median(a)),
                                            "p90": float(np.percentile(a, 90)), "under_32": float((a < 32).mean())},
               "calibration": {k: {"defect": len(v[0]), "normal": len(v[1])} for k, v in conditions.items()},
               "files": {part: [stem(c, i) for c, i, _ in rows] for part, rows in split.items()}}
    for part, names in summary["files"].items():
        dup = len(names) - len(set(names))
        if dup:   # 같은 폴더에 같은 이름 → 앞의 영상이 덮어써진다
            print(f"경고: {part} 분할에서 이름 {dup}개가 겹쳐 덮어써졌다 (--legacy-names 를 빼면 겹치지 않는다)")
    (args.out / "split.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
