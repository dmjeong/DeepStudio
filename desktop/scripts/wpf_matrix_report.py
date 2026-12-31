"""Validate all Windows model runs and keep a readable ledger without weights."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "packaging/windows/models/default-model-catalog.json"
STAGES = "train", "checkpoint_inference", "export", "onnx_inference"
FIXTURE = {"images": {"train": 4, "val": 2, "test": 2}, "unique_rgb": 8}


def collect(folder, catalog):
    expected = {m["model_id"]: m["task"] for m in catalog["models"]}
    if not expected or len(expected) != len(catalog["models"]):
        raise ValueError("Invalid catalog")
    rows = {}
    for path in sorted(folder.rglob("model-acceptance.json")):
        data = json.loads(path.read_bytes())
        if not data["platform"].startswith("Windows-") or data["registry_model_count"] != len(expected):
            raise ValueError(f"Wrong platform or registry in {path}")
        if Counter(data["selected"]) != Counter(model["model_id"] for model in data["models"]):
            raise ValueError(f"Unreported models in {path}")
        for item in data["models"]:
            name = item["model_id"]
            opts, train = item["options"], item["train"]
            if name in rows or expected.get(name) != item["task"] or opts["model_id"] != name:
                raise ValueError(f"Duplicate or mismatched model: {name}")
            if (item.get("status") != "passed" or item.get("fixture") != FIXTURE
                    or any(item.get(stage, {}).get("status") != "passed" for stage in STAGES)
                    or any(item[stage]["images"] != 2 for stage in ("checkpoint_inference", "onnx_inference"))
                    or train["runtime"]["device"] != "cpu" or train["runtime"].get("error")
                    or opts["device"] != "cpu" or train["epochs"] < 1 or not train.get("checkpoint_sha256")
                    or not 1 <= train["best_epoch"] <= train["epochs"]
                    or item["export"]["bytes"] <= 0 or item["export"]["graphs"] <= 0):
                raise ValueError(f"Incomplete Windows CPU trial: {name}")
            rows[name] = [item["task"], name, opts["training_mode"], item.get("pretrained_asset") or "",
                          opts["input_size"], train["epochs"], train["best_epoch"], train["runtime"]["device"],
                          *(item[stage]["status"] for stage in STAGES), item["export"]["graphs"],
                          data["packages"]["torch"], data["packages"]["onnxruntime"], train["checkpoint_sha256"]]
    missing = set(expected) - set(rows)
    if missing:
        raise ValueError(f"Missing trials: {sorted(missing)}")
    return [rows[name] for name in expected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    rows = collect(args.folder, json.loads(CATALOG.read_bytes()))
    with args.csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["태스크", "모델 ID", "학습 방식", "사용한 사전학습 자산", "입력", "에폭", "Best", "장치",
                         "학습 또는 특징 수집", "저장본 추론", "FP32 ONNX 변환", "ONNX 추론", "그래프 수",
                         "torch", "onnxruntime", "체크포인트 SHA-256"])
        writer.writerows(rows)
    summary = (f"Windows CPU · {len(rows)}/{len(rows)} models passed ({dict(Counter(r[0] for r in rows))}). "
               "Per model: 4 training + 2 validation + 2 distinct test images. "
               "Synthetic functionality checks only. GPU and production accuracy not evaluated.")
    print(summary)
    if destination := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(destination, "a", encoding="utf-8") as stream:
            stream.write(summary + "\n")


if __name__ == "__main__":
    main()
