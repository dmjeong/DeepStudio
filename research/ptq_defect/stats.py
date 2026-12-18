"""통계 요약: 게이트 오거부율, 판정 변화 신뢰구간, McNemar 정확 검정.

사용법:
    python stats.py results/results.json [--json out.json]

출력 항목
- 게이트 표: 변형마다 평균 게이트(픽셀 일치율, IoU)와 판정 게이트(판정 변화 0건) 결과
- 해로운 변형(검출 손실 또는 알람 증가)을 각 게이트가 몇 개 받아들였는지
- 해롭지 않은 변형을 판정 게이트가 몇 개 거부했는지(오거부율, Clopper-Pearson 95% CI)
- INT8 변형마다 판정 변화 수와 95% CI, '나빠진 판정 vs 좋아진 판정'의 McNemar 정확 검정 p

McNemar 정확 검정은 짝지은 판정(같은 영상에서 FP32와 INT8)의 불일치 쌍만 쓰므로
'나빠진 수'와 '좋아진 수'에 대한 이항 검정(p=0.5)과 같다.
"""
import argparse
import json

from scipy.stats import beta, binomtest

from summarize import gates


def clopper_pearson(k, n, alpha=0.05):
    """이항 비율 k/n의 정확한 양측 신뢰구간."""
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def n_test_images(test):
    """시험 영상 수 = 영상 단위 혼동행렬의 합."""
    return test["tp_img"] + test["fp_img"] + test["fn_img"] + test["tn_img"]


def analyse(results):
    out = {"gates": {}, "variants": []}
    harm_total = avg_accept_harm = dec_accept_harm = 0
    safe_total = dec_reject_safe = avg_reject_safe = 0
    for model, rows in results.items():
        g_rows = gates(rows)
        out["gates"][model] = g_rows
        for name, g in g_rows.items():
            if g["harm"]:
                harm_total += 1
                avg_accept_harm += bool(g["average_gate"])
                dec_accept_harm += bool(g["decision_gate"])
            else:
                safe_total += 1
                dec_reject_safe += not g["decision_gate"]
                avg_reject_safe += not g["average_gate"]
        for name in sorted(rows):
            if name == "fp32" or "test" not in rows[name]:
                continue
            t = rows[name]["test"]
            n = n_test_images(t)
            worse = t["alarm_added"] + t["detection_lost"]       # 정상→알람, 검출→놓침
            better = t["alarm_removed"] + t["detection_gained"]  # 알람→정상, 놓침→검출
            p = binomtest(worse, worse + better, 0.5).pvalue if worse + better else 1.0
            lo, hi = clopper_pearson(t["decision_flips"], n)
            out["variants"].append({
                "model": model, "variant": name, "n_test": n, "flips": t["decision_flips"],
                "flip_ci95": [lo, hi], "worse": worse, "better": better, "mcnemar_p": p,
                "pixel_agreement": t["pixel_agreement"],
            })
    lo, hi = clopper_pearson(dec_reject_safe, safe_total) if safe_total else (0.0, 0.0)
    out["summary"] = {
        "variants": harm_total + safe_total,
        "harmful": harm_total,
        "average_gate_accepted_harmful": avg_accept_harm,
        "decision_gate_accepted_harmful": dec_accept_harm,
        "not_harmful": safe_total,
        "decision_gate_false_rejections": dec_reject_safe,
        "decision_gate_false_rejection_ci95": [lo, hi],
        "average_gate_rejected_not_harmful": avg_reject_safe,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--json", help="통계를 JSON으로도 저장")
    args = ap.parse_args()
    stats = analyse(json.load(open(args.results, encoding="utf-8")))
    s = stats["summary"]
    print(f"변형 {s['variants']}개 중 해로운 변형 {s['harmful']}개")
    print(f"  평균 게이트가 받아들인 해로운 변형: {s['average_gate_accepted_harmful']}")
    print(f"  판정 게이트가 받아들인 해로운 변형: {s['decision_gate_accepted_harmful']}")
    lo, hi = s["decision_gate_false_rejection_ci95"]
    print(f"  판정 게이트 오거부: {s['decision_gate_false_rejections']}/{s['not_harmful']} "
          f"(95% CI {lo*100:.0f}-{hi*100:.0f}%)")
    print()
    print(f"{'model':18s} {'variant':34s} flips  [95% CI]           worse better  McNemar p")
    for v in stats["variants"]:
        lo, hi = v["flip_ci95"]
        print(f"{v['model']:18s} {v['variant']:34s} {v['flips']:4d}  [{lo*100:5.2f}%, {hi*100:5.2f}%]  "
              f"{v['worse']:5d} {v['better']:6d}  {v['mcnemar_p']:.3f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
