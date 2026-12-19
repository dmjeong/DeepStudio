#!/usr/bin/env bash
# 모델마다: 학습·FP32 내보내기 → INT8(보정 4조건) → RAMP(민감도 3조건) → 평가 → 지연 → 분석
# 사용: pipeline.sh <python> <prepare 출력 폴더> <작업 폴더> <에폭> 모델...
# 선택 환경 변수
#   SEED=<n>          학습 시드 (없으면 첫 실행과 같이 torch만 0으로 고정)
#   SKIP_LATENCY=1    지연 측정 생략 (시드 반복: 같은 구조라 지연은 시드와 무관)
#   MIN_AREA=<px>     분석의 최소 결함 면적 (기본 32, VisA는 8)
set -euo pipefail
PY=$1; DATA=$2; WORK=$3; EPOCHS=$4; shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
SEED_ARGS=(); [ -n "${SEED:-}" ] && SEED_ARGS=(--seed "$SEED")
AREA_ARGS=(); [ -n "${MIN_AREA:-}" ] && AREA_ARGS=(--min-area "$MIN_AREA")
for MODEL in "$@"; do
  if [ ! -f "$WORK/models/$MODEL/trained.json" ]; then
    "$PY" "$HERE/train_models.py" "$DATA/app" "$WORK/models" --models "$MODEL" --epochs "$EPOCHS" --batch 8 --threads 4 "${SEED_ARGS[@]}"
  fi
  A=(--data "$DATA" --models-root "$WORK/models" --results "$WORK/results" --model "$MODEL" --threads 4)
  "$PY" "$HERE/run_ptq.py" quant "${A[@]}"
  "$PY" "$HERE/run_ptq.py" ramp "${A[@]}" --ramp-calib normal
  "$PY" "$HERE/run_ptq.py" eval "${A[@]}"
  if [ -z "${SKIP_LATENCY:-}" ]; then
    "$PY" "$HERE/run_ptq.py" latency "${A[@]}" --repeats 30
    "$PY" "$HERE/run_ptq.py" latency "${A[@]}" --repeats 10 --threads 1
  fi
  "$PY" "$HERE/run_ptq.py" analyze "${A[@]}" "${AREA_ARGS[@]}" > "$WORK/results/analyze_$MODEL.txt"
  echo "== done $MODEL"
done
