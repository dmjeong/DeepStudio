#!/usr/bin/env bash
# 학습 시드 반복: 데이터셋 하나 × 시드 하나
#   세 모델 학습(시드 고정) → INT8 보정 4조건 → RAMP 3조건 → 부분 INT8 → RAMP 연결 확장 → 평가 → 분석·통계
#   지연은 측정하지 않는다 (모델 구조가 같아 시드와 무관; 첫 실행 값을 쓴다).
# 사용: run_seeds.sh <python> <prepare 출력 폴더> <작업 폴더> <시드> <최소 면적 px>
# 다시 실행하면 끝난 학습·변환·평가는 건너뛰고(last.pt에서 이어 학습), 모두 끝났으면 바로 끝난다.
set -euo pipefail
PY=$1; DATA=$2; WORK=$3; SEED=$4; MIN_AREA=$5
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$WORK/seed_done" ] && { echo "== already done $WORK"; exit 0; }
mkdir -p "$WORK/results"
export SEED MIN_AREA SKIP_LATENCY=1

# 1) 학습 + 기본 변환·평가 (CNN+VSS는 처음부터 학습이라 40에폭, 사전학습 CNN은 25에폭: 첫 실행과 같음)
"$HERE/pipeline.sh" "$PY" "$DATA" "$WORK" 40 vmamba_cnn_seg
"$HERE/pipeline.sh" "$PY" "$DATA" "$WORK" 25 unet_mobilenetv2 unet_resnet18

# 2) 진단 변형: 부분 INT8(SS2D가 없는 CNN은 no_ss2d·ss2d_only를 자동으로 건너뜀), RAMP 연결 연산 확장
for M in vmamba_cnn_seg unet_mobilenetv2 unet_resnet18; do
  A=(--data "$DATA" --models-root "$WORK/models" --results "$WORK/results" --model "$M" --threads 4)
  "$PY" "$HERE/run_ptq.py" scope "${A[@]}"
  "$PY" "$HERE/run_ptq.py" ramp "${A[@]}" --extra-bridges Clip Concat Resize
  "$PY" "$HERE/run_ptq.py" eval "${A[@]}"
done

# 3) 분석 · 표 · 통계 · 판정 여유
R="$WORK/results"
"$PY" "$HERE/run_ptq.py" analyze --data "$DATA" --models-root "$WORK/models" --results "$R" --min-area "$MIN_AREA" > "$R/analyze_all.txt"
"$PY" "$HERE/summarize.py" "$R/results.json" > "$R/summary.md"
"$PY" "$HERE/stats.py" "$R/results.json" --json "$R/stats.json" > "$R/stats.txt"
for M in vmamba_cnn_seg unet_mobilenetv2 unet_resnet18; do
  "$PY" "$HERE/margin.py" "$R" "$M" "$MIN_AREA" > /dev/null
  "$PY" "$HERE/calib_ranges.py" "$R/$M" >> "$R/calibration_ranges.txt"
done

# 4) 디스크 절약: 학습이 끝난 모델의 이어 학습용 last.pt는 지운다 (best.pt와 FP32 ONNX는 남김)
rm -f "$WORK"/models/*/last.pt
touch "$WORK/seed_done"
echo "== seed done $WORK"
