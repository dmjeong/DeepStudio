"""'무엇을 배포하나': 모델·실행마다 판정 게이트를 통과한 변환 중 가장 빠른 것을 고르면 무엇이 되고, 안전한가.

사용법 (research/ptq_defect 에서):
    python deploy_choice.py [--exp <실험 폴더>] [--json results/seeds/deploy_choice.json]

    모델 × 실행(27) ─▶ 변환 12~14개 ─▶ 판정 게이트(허용치 k) 통과 ─▶ 가장 빠른 것 = 배포 후보
                                                                     ├─ 속도: FP32 대비 1스레드 지연 비
                                                                     ├─ 테스트에서 해로운가
                                                                     └─ 해롭다면 ±4px 재검사가 해로운 영상을 모두 잡나

속도: 지연은 첫 시드(시드 0)에서만 쟀다. 구조가 같은 전부-INT8·부분 INT8 은 시드와 무관하므로 같은 데이터셋의
      시드 0 값을 쓴다. RAMP 는 시드마다 고른 층이 다를 수 있어, --exp 를 주면 각 RAMP 모델의 INT8 Conv 수를
      시드 0 과 비교해 다르면 표시한다(그 경우 속도는 근사).
재검사: results/seeds/review_band.json (k=0) · review_band_k2.json (k=2) 의 해로운 영상 목록을 쓴다.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from summarize import gates  # noqa: E402

RUNS = [("KolektorSDD2", 0, "results", "main"), ("KolektorSDD2", 1, "results/seeds/ksdd2_s1", "seeds/ksdd2_s1"),
        ("KolektorSDD2", 2, "results/seeds/ksdd2_s2", "seeds/ksdd2_s2"), ("VisA", 0, "results/visa", "visa"),
        ("VisA", 1, "results/seeds/visa_s1", "seeds/visa_s1"), ("VisA", 2, "results/seeds/visa_s2", "seeds/visa_s2"),
        ("MVTec AD", 0, "results/mvtec", "mvtec"), ("MVTec AD", 1, "results/seeds/mvtec_s1", "seeds/mvtec_s1"),
        ("MVTec AD", 2, "results/seeds/mvtec_s2", "seeds/mvtec_s2")]
SEED0 = {"KolektorSDD2": "results", "VisA": "results/visa", "MVTec AD": "results/mvtec"}
NAMES = {"unet_resnet18": "U-Net ResNet18", "unet_mobilenetv2": "U-Net MobileNetV2", "vmamba_cnn_seg": "CNN + VSS"}
BAND_W = 4


def kind(variant):
    if variant.startswith("int8_"):
        return "all-INT8"
    if variant.startswith("ramp"):
        return "RAMP"
    return variant.replace("scope_normal_", "").replace("_", "-")     # encoder-only, decoder-only, ss2d-only, no-ss2d


def int8_convs(model_json):
    """INT8 로 도는 Conv 수 = 가중치가 DequantizeLinear 를 거쳐 들어오는 Conv 수 (model.json 의 model_path 를 읽는다)."""
    import onnx
    path = model_json.parent / json.loads(model_json.read_text(encoding="utf-8"))["model_path"]
    m = onnx.load(str(path), load_external_data=False)
    deq = {n.output[0] for n in m.graph.node if n.op_type == "DequantizeLinear"}
    return sum(1 for n in m.graph.node if n.op_type == "Conv" and len(n.input) > 1 and n.input[1] in deq)


def band_caught(review, ds, seed, model, variant):
    """재검사 결과 파일에서 이 변환의 해로운 영상이 ±4px 구간에서 모두 잡히는지."""
    for m in review["missed"]:
        if (m["dataset"], m["seed"], m["model"], m["variant"]) == (ds, seed, model, variant):
            lo, hi = max(1, m["area_min"] - BAND_W), m["area_min"] + BAND_W
            hits = [lo <= h["int8_largest"] < hi for h in m["harmful_images"]]
            return bool(hits) and all(hits)
    return None                                                     # 목록에 없음 = 게이트를 통과한 해로운 변환이 아님


def choose(k, review, exp=None):
    latency = {ds: json.load(open(HERE / p / "results.json")) for ds, p in SEED0.items()}
    rows = []
    for ds, seed, res_dir, work in RUNS:
        res = json.load(open(HERE / res_dir / "results.json"))
        for model, by_variant in res.items():
            fp_ms = latency[ds][model]["fp32"]["latency_t1"]["median_ms"]
            cands = []
            for name, g in gates(by_variant).items():
                val = by_variant[name]["val"]
                if val["decision_flips"] + val["components_added"] + val["components_removed"] > k:
                    continue
                ms = latency[ds][model][name]["latency_t1"]["median_ms"]
                approx = False
                if exp is not None and name.startswith("ramp") and seed != 0:
                    here = int8_convs(exp / work / "results" / model / name / "model.json")
                    base = int8_convs(exp / SEED0_WORK[ds] / "results" / model / name / "model.json")
                    approx = here != base
                cands.append({"variant": name, "speedup": fp_ms / ms, "harm": g["harm"],
                              "test_flips": g["test_flips"], "approx_speed": approx})
            best = max(cands, key=lambda c: c["speedup"]) if cands else None
            row = {"dataset": ds, "seed": seed, "model": model, "candidates": len(cands), "choice": best}
            if best and best["harm"]:
                row["band_catches"] = band_caught(review, ds, seed, model, best["variant"])
            rows.append(row)
    return rows


SEED0_WORK = {"KolektorSDD2": "main", "VisA": "visa", "MVTec AD": "mvtec"}


def summarize(rows, k):
    print(f"\n## 판정 게이트 허용치 k = {k}: 통과한 변환 중 가장 빠른 것\n")
    print("| 모델 | 통과 후보가 있는 실행 | 고른 종류 | 속도 (1스레드, 중앙값 [범위]) | 테스트에서 해로움 | 그중 ±4px 재검사로 모두 잡힘 |")
    print("|---|---|---|---|---|---|")
    import statistics as st
    out = {}
    for model in NAMES:
        sel = [r for r in rows if r["model"] == model]
        chosen = [r for r in sel if r["choice"]]
        kinds = {}
        for r in chosen:
            kinds[kind(r["choice"]["variant"])] = kinds.get(kind(r["choice"]["variant"]), 0) + 1
        sp = [r["choice"]["speedup"] for r in chosen]
        harm = [r for r in chosen if r["choice"]["harm"]]
        caught = sum(1 for r in harm if r.get("band_catches"))
        out[model] = {"runs": len(sel), "with_candidate": len(chosen), "kinds": kinds,
                      "speedup_median": st.median(sp) if sp else None, "speedup_min": min(sp) if sp else None,
                      "speedup_max": max(sp) if sp else None, "harmful": len(harm), "band_caught": caught,
                      "approx_speed": sum(1 for r in chosen if r["choice"]["approx_speed"])}
        kinds_s = ", ".join(f"{k_} {n}" for k_, n in sorted(kinds.items(), key=lambda x: -x[1]))
        sp_s = f"{st.median(sp):.2f}× [{min(sp):.2f}–{max(sp):.2f}]" if sp else "–"
        print(f"| {NAMES[model]} | {len(chosen)}/{len(sel)} | {kinds_s} | {sp_s} | {len(harm)}/{len(chosen)} | {caught}/{len(harm)} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=HERE / "results/seeds/deploy_choice.json")
    args = ap.parse_args()
    result = {}
    for k, review_file in ((0, "review_band.json"), (2, "review_band_k2.json")):
        review = json.load(open(HERE / "results/seeds" / review_file))
        rows = choose(k, review, args.exp)
        result[f"k{k}"] = {"rows": rows, "summary": summarize(rows, k)}
        approx = sum(1 for r in rows if r["choice"] and r["choice"]["approx_speed"])
        if args.exp is not None:
            print(f"\n(RAMP 가 시드 0 과 다른 수의 INT8 Conv 를 고른 경우 — 속도는 근사: {approx}개)")
    # 참고: 흔히 하는 대로 '정상 영상 보정 전부-INT8' 을 그대로 배포하면
    base = []
    for ds, seed, res_dir, _ in RUNS:
        res = json.load(open(HERE / res_dir / "results.json"))
        for model, by_variant in res.items():
            base.append(gates(by_variant)["int8_normal"]["harm"])
    print(f"\n참고: 정상 보정 전부-INT8 을 게이트 없이 배포하면 해로운 경우 {sum(base)}/{len(base)}")
    result["baseline_int8_normal_harmful"] = [sum(base), len(base)]
    args.json.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
