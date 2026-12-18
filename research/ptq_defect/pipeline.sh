#!/usr/bin/env bash
# 모델마다: 학습·FP32 내보내기 → INT8(보정 4조건) → RAMP(민감도 3조건) → 평가 → 지연 → 분석
# 사용: pipeline.sh <python> <prepare 출력 폴더> <작업 폴더> <에폭> 모델...
set -euo pipefail
PY=$1; DATA=$2; WORK=$3; EPOCHS=$4; shift 4
HERE=$(cd "$(dirname "$0")" && pwd)
for MODEL in "$@"; do
  if [ ! -f "$WORK/models/$MODEL/trained.json" ]; then
    "$PY" "$HERE/train_models.py" "$DATA/app" "$WORK/models" --models "$MODEL" --epochs "$EPOCHS" --batch 8 --threads 4
  fi
  A=(--data "$DATA" --models-root "$WORK/models" --results "$WORK/results" --model "$MODEL" --threads 4)
  "$PY" "$HERE/run_ptq.py" quant "${A[@]}"
  "$PY" "$HERE/run_ptq.py" ramp "${A[@]}" --ramp-calib normal
  "$PY" "$HERE/run_ptq.py" eval "${A[@]}"
  "$PY" "$HERE/run_ptq.py" latency "${A[@]}" --repeats 30
  "$PY" "$HERE/run_ptq.py" latency "${A[@]}" --repeats 10 --threads 1
  "$PY" "$HERE/run_ptq.py" analyze "${A[@]}" > "$WORK/results/analyze_$MODEL.txt"
  echo "== done $MODEL"
done
