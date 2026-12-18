"""보정 세트 반복 추출 결과 요약 (RQ1 반복성).

    조건마다 draws개의 INT8 모델 → 시험 분할의 판정 변화(전체 · 나빠짐 · 좋아짐)의 평균 ± 표준편차, 최소~최대.
    조건 사이 차이가 같은 조건 안의 흩어짐보다 큰지 보려고, 조건별 평균의 범위와 조건 내 표준편차 평균을 함께 출력한다.
    Kruskal–Wallis 검정(조건 4개 × 뽑기 draws개, 판정 변화 수)으로 조건 효과를 본다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kruskal

results = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = {}
for model, rows in results.items():
    by = {}
    for name, row in rows.items():
        if not name.startswith("rs_") or "test" not in row:
            continue
        condition = name.split("_")[1]
        t = row["test"]
        by.setdefault(condition, []).append((t["decision_flips"], t["alarm_added"] + t["detection_lost"],
                                             t["alarm_removed"] + t["detection_gained"], t["pixel_agreement"]))
    summary = {}
    for condition, values in sorted(by.items()):
        v = np.array(values, float)
        summary[condition] = {"draws": len(v), "flips_mean": v[:, 0].mean(), "flips_sd": v[:, 0].std(ddof=1) if len(v) > 1 else 0.0,
                              "flips_min": v[:, 0].min(), "flips_max": v[:, 0].max(), "worse_mean": v[:, 1].mean(),
                              "better_mean": v[:, 2].mean(), "agreement_min": v[:, 3].min()}
    groups = [[x[0] for x in by[c]] for c in sorted(by)]
    test = kruskal(*groups) if len(groups) > 1 and all(len(g) > 1 for g in groups) else None
    means = [s["flips_mean"] for s in summary.values()]
    out[model] = {"conditions": summary, "between_condition_range": float(max(means) - min(means)) if means else None,
                  "within_condition_sd_mean": float(np.mean([s["flips_sd"] for s in summary.values()])) if summary else None,
                  "kruskal_p": float(test.pvalue) if test else None}
    print(f"## {model}  (Kruskal–Wallis p = {out[model]['kruskal_p']})")
    for condition, s in summary.items():
        print(f"  {condition:9s} flips {s['flips_mean']:.1f} ± {s['flips_sd']:.1f} [{s['flips_min']:.0f}–{s['flips_max']:.0f}]  "
              f"worse {s['worse_mean']:.1f}  better {s['better_mean']:.1f}  min agreement {s['agreement_min']:.5f}")
Path(sys.argv[1]).with_name("resample_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
