"""데이터셋 하나를 빼고 기준값을 고른 뒤, 뺀 데이터셋에서 확인한다 (leave-one-dataset-out).

사용법 (research/ptq_defect 에서):
    python lodo.py [--json results/seeds/lodo.json]

    고르기: 나머지 두 데이터셋(각 3시드)에서 판정 게이트 허용치 k 를 기준에 따라 고른다
    확인  : 뺀 데이터셋에서 그 k 의 (해로운 통과율, 무해한 차단율)
    기준 둘
      balanced  : 해로운 통과율 + 무해한 차단율 이 가장 작은 k
      safe      : 무해한 차단율 ≤ 20% 인 k 중 해로운 통과율이 가장 작은 k
    비교: 같은 데이터셋에서 고른 k(사후 최적)와, 원고에 쓴 k = 2 를 그대로 쓴 경우
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gate_sweep import DATASETS, DECISION_K, variants  # noqa: E402

KS = [k for k in DECISION_K if k <= 20]


def rates(rows, k):
    harmful = [r for r in rows if r["harm"]]
    harmless = [r for r in rows if not r["harm"]]
    acc = lambda r: r["val_flips"] + r["val_components"] <= k  # noqa: E731
    return (sum(acc(r) for r in harmful) / len(harmful), sum(not acc(r) for r in harmless) / len(harmless),
            sum(acc(r) for r in harmful), len(harmful), sum(not acc(r) for r in harmless), len(harmless))


def pick(rows, rule):
    best = None
    for k in KS:
        miss, fr, *_ = rates(rows, k)
        if rule == "balanced":
            score = miss + fr
        else:                                     # safe: 무해한 차단 20% 이하에서 해로운 통과 최소
            if fr > 0.20:
                continue
            score = miss
        if best is None or score < best[0] - 1e-12:
            best = (score, k)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=HERE / "results/seeds/lodo.json")
    args = ap.parse_args()
    rows = variants()
    out = {}
    print("| 뺀 데이터셋 | 기준 | 두 데이터셋에서 고른 k | 뺀 데이터셋: 해로운 통과 | 무해한 차단 | 같은 데이터셋에서 고른 k (사후) | k=2 그대로: 해로운 통과 · 무해한 차단 |")
    print("|---|---|---|---|---|---|---|")
    for held in DATASETS:
        train = [r for r in rows if r["dataset"] != held]
        test = [r for r in rows if r["dataset"] == held]
        for rule in ("balanced", "safe"):
            k = pick(train, rule)
            oracle = pick(test, rule)
            m, f, a, h, rj, hl = rates(test, k)
            m2, f2, a2, _, rj2, _ = rates(test, 2)
            out[f"{held}|{rule}"] = {"k": k, "oracle_k": oracle, "harmful_accepted": [a, h], "harmless_rejected": [rj, hl],
                                     "k2": {"harmful_accepted": [a2, h], "harmless_rejected": [rj2, hl]}}
            print(f"| {held} | {rule} | {k} | {a}/{h} ({100 * m:.0f}%) | {rj}/{hl} ({100 * f:.0f}%) | {oracle} | "
                  f"{a2}/{h} ({100 * m2:.0f}%) · {rj2}/{hl} ({100 * f2:.0f}%) |")
    args.json.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
