"""results.json → 논문 표(markdown)와 게이트 판정(RQ4).

    게이트 (검증 분할에서 판정, 시험 분할에서 결과 확인)
      평균 게이트  픽셀 일치 ≥ 0.999  그리고  결함 IoU 하락 ≤ 1%p
      판정 게이트  영상 판정 뒤집힘 0  그리고  결함 덩어리 추가·삭제 0
    시험에서의 손해 = FP32보다 찾은 정답 결함이 줄었거나, 결함 영상을 놓쳤거나, 정상 영상에 오검출이 새로 생김
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

NAMES = {"unet_resnet18": "U-Net ResNet18", "unet_mobilenetv2": "U-Net MobileNetV2", "vmamba_cnn_seg": "CNN + VSS"}


def gates(rows):
    fp = rows["fp32"]
    out = {}
    for name, row in rows.items():
        if name == "fp32" or "val" not in row:
            continue
        val, test = row["val"], row["test"]
        average = val["pixel_agreement"] >= 0.999 and (fp["val"]["iou"] - val["iou"]) <= 0.01
        decision = val["decision_flips"] == 0 and val["components_added"] + val["components_removed"] == 0
        lost = fp["test"]["found"] - test["found"]
        # 손해 = FP32보다 나빠진 판정 (결함을 놓침, 정상 영상에 오검출이 새로 생김). 판정이 '바뀐' 것과는 따로 센다:
        # 오검출이 사라지는 쪽으로 바뀌는 것은 손해가 아니지만, 검증된 FP32 동작과 다르다는 점은 같다.
        harm = lost > 0 or (test.get("detection_lost") or 0) > 0 or (test.get("alarm_added") or 0) > 0
        out[name] = {"average_gate": average, "decision_gate": decision, "test_lost_defects": lost,
                     "test_flips": test["decision_flips"], "test_changed_components":
                         test["components_added"] + test["components_removed"], "harm": harm,
                     **{k: test.get(k) for k in ("alarm_added", "alarm_removed", "detection_lost", "detection_gained")}}
    return out


def table(results):
    lines = ["| Model | Variant | Recall | False defects | Image AP | Defect IoU | Pixel agreement | Flips | Comp. +/- | 4-thread ms | 1-thread ms |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, rows in results.items():
        for name, row in rows.items():
            if "test" not in row:
                continue
            t = row["test"]
            agree = f"{t['pixel_agreement']:.5f}" if "pixel_agreement" in t else "—"
            flips = t.get("decision_flips", "—")
            comps = f"+{t['components_added']} / −{t['components_removed']}" if "components_added" in t else "—"
            ms4 = f"{row['latency_t4']['median_ms']:.1f}" if "latency_t4" in row else "—"
            ms1 = f"{row['latency_t1']['median_ms']:.1f}" if "latency_t1" in row else "—"
            lines.append(f"| {NAMES.get(model, model)} | {name} | {t['found']}/{t['defects']} ({t['recall']:.3f}) | "
                         f"{t['false']} | {t['ap']:.4f} | {t['iou']:.4f} | {agree} | {flips} | {comps} | {ms4} | {ms1} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, help="results.json")
    args = parser.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    print(table(results))
    print()
    for model, rows in results.items():
        if "fp32" not in rows:
            continue
        print(f"## {model} gates")
        for name, g in gates(rows).items():
            print(f"  {name:32s} avg={'accept' if g['average_gate'] else 'reject':6s} "
                  f"decision={'accept' if g['decision_gate'] else 'reject':6s} "
                  f"test lost={g['test_lost_defects']:+d} flips={g['test_flips']} changed={g['test_changed_components']}"
                  f" | alarm +{g['alarm_added']}/-{g['alarm_removed']} detection -{g['detection_lost']}/+{g['detection_gained']}"
                  f"{'  HARM' if g['harm'] else ''}")


if __name__ == "__main__":
    main()
