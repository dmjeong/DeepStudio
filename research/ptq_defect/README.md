# 결함 분할 모델의 CPU INT8 배포 실험 (KolektorSDD2 · VisA · MVTec AD)

논문 초안 "Defect-aware INT8 deployment of industrial defect segmentation on CPU"의 실험 코드입니다.
모든 변환은 앱이 실제로 쓰는 경로(`export.quantize_onnx.quantize_segment`, `export.benchmark_ramp.create_candidate`)를 그대로 호출합니다.

```
prepare_ksdd2.py   KolektorSDD2 → 640×232 (축소 없음) 학습/검증/시험 + 보정 조건 4가지
prepare_anomaly.py VisA · MVTec AD → 지도 학습용 재분할(결함 영상을 학습에도) + 한 크기로 맞춤 + 보정 조건 4가지
train_models.py    train_builtin으로 학습 → FP32 ONNX + JSON 내보내기
run_ptq.py         quant · ramp · scope · eval · latency · analyze
pipeline.sh        모델 하나에 quant → ramp → eval → latency → analyze
summarize.py       결과 표 + 게이트 판정 (평균 게이트 / 판정 게이트)
resample_summary.py 보정 세트 반복 추출 결과 (조건별 판정 변화 평균 ± 표준편차, Kruskal–Wallis)
margin.py          뒤집힌 판정이 면적 기준 근처였는지 (FP32·INT8 가장 큰 덩어리)
stats.py           게이트 오거부율 · 판정 변화 95% CI · McNemar 정확 검정 (나빠진 판정 vs 좋아진 판정)
collect_results.py 작업 폴더에서 저장소에 남길 작은 결과 파일만 모음 (영상별 판정 CSV 포함)
calib_ranges.py    보정 조건별 INT8 활성값 범위 비율 (정상 보정이 디코더 범위를 얼마나 좁게 잡는지)
run_seeds.sh       학습 시드 반복: 데이터셋 하나 × 시드 하나를 학습부터 통계까지 (지연 측정 생략)
seeds_summary.py   시드별 결과를 모아 게이트 합계·모델별 숫자·판정 변화 수별 게이트 통과(실제 vs 검증 n장 기대)·주장 유지 여부를 표로
results/           이 실험의 결과 (아래)
```

## 재현

```bash
# 0) 데이터와 가중치 (KolektorSDD2: CC BY-NC-SA 4.0)
curl -L -o KolektorSDD2.zip https://go.vicos.si/kolektorsdd2 && unzip KolektorSDD2.zip -d ksdd2
python -m models.prepare_builtin_assets --output assets --only resnet18,mobilenet_v2   # PYTHONPATH=gui:python
export DVS_BUILTIN_ASSETS_DIR=$PWD/assets

# 1) 분할·보정 폴더
python research/ptq_defect/prepare_ksdd2.py ksdd2 exp/ksdd2

# 2) 모델별 전체 실험 (학습 → INT8 4조건 → RAMP 3조건 → 평가 → 지연)
research/ptq_defect/pipeline.sh python exp/ksdd2 exp/main 40 vmamba_cnn_seg
research/ptq_defect/pipeline.sh python exp/ksdd2 exp/main 25 unet_mobilenetv2 unet_resnet18

# 3) 진단 변형: 네트워크 부분만 INT8 / RAMP 연결 연산 추가 (모델마다)
python research/ptq_defect/run_ptq.py scope --model unet_resnet18 --data exp/ksdd2 --models-root exp/main/models --results exp/main/results
python research/ptq_defect/run_ptq.py ramp  --model unet_resnet18 --extra-bridges Clip Concat Resize --data exp/ksdd2 --models-root exp/main/models --results exp/main/results
python research/ptq_defect/run_ptq.py eval  --model unet_resnet18 --data exp/ksdd2 --models-root exp/main/models --results exp/main/results

# 4) 표·게이트·여유 분석
python research/ptq_defect/run_ptq.py analyze --data exp/ksdd2 --models-root exp/main/models --results exp/main/results
python research/ptq_defect/summarize.py exp/main/results/results.json
python research/ptq_defect/margin.py exp/main/results unet_resnet18
python research/ptq_defect/stats.py exp/main/results/results.json
```

4코어 CPU 기준 전체 약 5~6시간입니다(ResNet18 학습이 가장 깁니다). 학습이 중간에 끊기면 같은 명령을 다시 실행하세요. `last.pt`에서 이어 학습하고, 끝난 변환·평가는 건너뜁니다.

### 보정 세트 반복 추출 (RQ1 반복성)

```bash
for M in vmamba_cnn_seg unet_mobilenetv2 unet_resnet18; do
  python research/ptq_defect/run_ptq.py resample --model $M --draws 5 --data exp/ksdd2 --models-root exp/main/models --results exp/main/resample
  python research/ptq_defect/run_ptq.py eval     --model $M --data exp/ksdd2 --models-root exp/main/models --results exp/main/resample
done
python research/ptq_defect/run_ptq.py analyze --data exp/ksdd2 --models-root exp/main/models --results exp/main/resample
python research/ptq_defect/resample_summary.py exp/main/resample/results.json
```

### 학습 시드 반복 (시드 0·1·2)

첫 실행이 시드 0이다(`torch.manual_seed(0)`만 고정, 증강의 `random`은 고정하지 않았고 끊긴 학습은 `last.pt`에서 이어 했다).
시드 1·2는 `train_models.py --seed`로 torch·random·numpy를 모두 고정한다. 같은 시드로 두 번 학습하면 가중치가 같고, 시드가 다르면 달라지는 것을 확인했다.

```bash
# 데이터셋 하나 × 시드 하나 (최소 면적: KolektorSDD2·MVTec AD 32, VisA 8)
research/ptq_defect/run_seeds.sh python exp/ksdd2 exp/seeds/ksdd2_s1 1 32
research/ptq_defect/run_seeds.sh python exp/ksdd2 exp/seeds/ksdd2_s2 2 32
# 모으기
python research/ptq_defect/seeds_summary.py \
  --run KolektorSDD2 0 research/ptq_defect/results/results.json \
  --run KolektorSDD2 1 exp/seeds/ksdd2_s1/results/results.json \
  --run KolektorSDD2 2 exp/seeds/ksdd2_s2/results/results.json
```

4코어 CPU에서 시드 하나당 학습만 약 14시간(KolektorSDD2 4.2, VisA 4.4, MVTec AD 5.7시간)이다.

결과는 `results/seeds/<데이터셋>_s<시드>/`(collect_results.py가 모은 파일 + stats.txt · calibration_ranges.txt · analyze_all.txt)와
`results/seeds/seeds_summary_<데이터셋>.md/.json`(시드 0·1·2 비교)에 있다.

KolektorSDD2 (시드 0·1·2) 요약
- 모델 성질에 관한 주장(MobileNetV2 인코더만 INT8이 전체 INT8보다 판정을 더 바꿈, CNN+VSS에서 SS2D만 INT8이 가장 적게 바꿈)은 세 시드 모두 유지.
- 평균 게이트는 해로운 변형을 18/19, 28/33, 17/19 통과시켰다.
- 판정 게이트가 통과시킨 해로운 변형은 1, 13, 0개. 시드 1의 13개는 대부분 테스트에서 1장만 바뀐 변형이고,
  그 판정 변화의 절반(13/27)은 FP32와 INT8의 가장 큰 덩어리가 둘 다 최소 면적 32px의 ±4px 안(예: 31 → 32px)이었다.
  검증 169장 무변화가 보증하는 변화율은 약 3/169 = 1.8%라서 이런 변화는 원리적으로 걸러지지 않는다.

VisA (시드 0·1·2, 최소 면적 8px) 요약
- MobileNetV2 인코더만 INT8(46·45·44건)이 전체 INT8(최대 18·22·25건)보다 판정을 더 바꾸는 것은 세 시드 모두 유지.
- CNN+VSS에서 SS2D만 INT8이 가장 적게 바꾸는 것은 시드 0·1에서 유지, 시드 2에서는 SS2D만 2건 vs 디코더만 1건으로 한 장 차이로 깨졌다
  (이 시드는 전체 INT8도 1–4건이라 부분 INT8끼리의 차이가 잡음 수준).
- 평균 게이트는 해로운 변형을 28/29, 30/31, 24/27 통과시켰다.
- 판정 게이트가 통과시킨 해로운 변형은 4, 0, 0개이고 모두 테스트 판정 변화 1장 이하다.
  세 시드 합계로 2–4장 바뀐 변형 0/20(독립 가정 기대 7.2), 5장 이상 0/57(기대 2.3)을 통과시켜 독립 가정보다 훨씬 잘 잡는다.
  대가로 무해한 변형도 8/9, 6/7, 7/11을 거부했다(합계 21/27).
- 보정 세트의 효과는 시드·모델마다 방향이 바뀐다. 시드 2의 ResNet18은 결함 포함 보정(balanced·defect)에서 FP32보다 유의하게 나빴고
  (나빠짐 11 vs 좋아짐 1, McNemar p = 0.006·0.012), 같은 시드의 MobileNetV2는 defect 보정에서 유의하게 좋아졌다(18 vs 7, p = 0.043).
  시드 0·1에서는 전체 INT8 변형 중 유의한 것이 없었다.

MVTec AD (시드 0·1·2, 최소 면적 32px) 요약
- MobileNetV2 인코더만 INT8(45·76·32건)이 전체 INT8(최대 26·36·20건)보다 판정을 더 바꾸는 것, CNN+VSS에서 SS2D만 INT8(3·5·4건)이
  가장 적게 바꾸는 것은 세 시드 모두 유지.
- 판정 게이트가 통과시킨 해로운 변형은 세 시드 모두 0개(합계 0/77). 무해한 변형 오거부는 5/5, 2/14, 8/18.
- 평균 게이트는 해로운 변형을 18/33, 9/24, 14/20 통과시켰다. 시드 1은 절반 미만(9/24)이라 "평균 게이트가 해로운 변형 대부분을 통과시킨다"는
  주장이 이 실행에서만 깨진다. MVTec AD의 해로운 변형은 판정 변화가 커서(5장 이상 56/77) 픽셀 일치율 0.999 기준에도 걸리는 경우가 많다.
- 전체 INT8 변형 중 McNemar 유의한 것은 세 시드 모두 없다.
- 시드 1 ResNet18의 정상 보정 INT8은 판정은 거의 그대로인데(테스트 TP 351 → 349, FP 11 → 10, AP 0.960 → 0.957) 픽셀 IoU가 0.694 → 0.263(−43.1pt)으로 무너졌다.
  `mask_area.py`로 보면 FP32 마스크의 36%만 남고(총면적 0.38배) FP32 양성 픽셀의 확률이 중앙값 −183/255 내려갔는데 영상 점수는 −0.018만 내려갔다.
  즉 결함 중심의 최고점은 살아 있고 가장자리가 깎이는 과소 분할이라 판정 지표로는 안 보인다. 두 게이트는 모두 이 변형을 거부했다.
  결함 포함 보정(defect)은 같은 모델에서 마스크를 98% 유지했다.
- 보정 활성값 범위 비율은 위험한 모델은 가리키지만 어느 시드가 무너질지는 가리지 못한다. MVTec AD ResNet18은 세 시드 모두
  디코더 중앙값 비율(조건 / normal)이 세 보정 조건 전부에서 2.4 이상(2.4–4.1)인 유일한 모델이고
  (나머지 24개 모델 실행은 적어도 한 조건이 2.1 이하), 세 시드 중 둘에서 마스크가 줄었다
  (시드 0 IoU −3.0pt, 시드 1 −43.1pt). 그러나 비율 크기는 시드 0이 3.1–4.1, 시드 1이 2.4–3.3, 시드 2가 2.4–4.0으로 피해 크기와 순서가 맞지 않는다.
  시드 1만 최대 비율이 가장 깊은 디코더 블록(dec4)과 그 뒤 Resize에 있었고(6.5–9.7배, 시드 0·2의 최대는 dec1에서 4.2–7.8배),
  한 사례라 가설로만 적는다. 시드 0 MVTec AD · VisA의 범위 비율은 `results/mvtec/` · `results/visa/calibration_ranges.txt`에 새로 계산해 넣었다.

마스크 면적 비교 (`results/seeds/mask_area_all.md`, 27개 모델 실행 × 정상·결함 보정)

```
FP32 마스크 유지율 = |FP32 ∩ INT8| / |FP32|   (FP32가 결함을 그린 테스트 영상)

            최솟값   0.90 미만인 실행
int8_normal  0.36    MVTec s1 R18 0.36 · KSDD2 s1 VSS 0.85 · MVTec s1 VSS 0.89
int8_defect  0.95    없음
```

정상 영상만으로 보정하면 결함 영역의 큰 활성값이 잘린 것으로 보이며, 크게 틀어질 때는 마스크가 줄어드는 쪽이었다
(늘어난 쪽은 총면적 최대 1.06배). 결함 포함 보정은 27개 실행 모두에서 FP32 마스크를 95% 이상 유지했고
FP32 양성 픽셀의 확률 변화 중앙값도 모두 0이었다.

```bash
python research/ptq_defect/mask_area.py "MVTec-s1-R18=exp/seeds/mvtec_s1/results/unet_resnet18" --variants int8_normal int8_defect
```

세 데이터셋 × 세 시드 합계 (`results/seeds/seeds_summary_all.md/.json`)

```
변형 342개 ─┬─ 해로운 변형 235 ─┬─ 평균 게이트 통과 186 (79%)
            │                   └─ 판정 게이트 통과  18 ( 8%)  ← 13개가 KolektorSDD2 시드 1
            └─ 무해한 변형 107 ──── 판정 게이트 오거부 50 (47%)

판정 게이트 통과 / 해로운 변형 (테스트 판정 변화 수별, 괄호는 독립 가정 기대치)
  0장 1/2 (2.0) · 1장 13/28 (21.2) · 2–4장 3/57 (26.3) · 5장 이상 1/148 (13.6)
  KolektorSDD2 시드 1 제외: 1장 4/19 (13.6) · 2–4장 0/46 (19.6) · 5장 이상 0/135 (10.3)
```

- 모델 주장: MobileNetV2 비가산성은 9/9 실행, CNN+VSS의 SS2D만 최소는 8/9 실행(VisA 시드 2에서 한 장 차이로 깨짐)에서 유지.
- 평균 게이트가 해로운 변형의 절반 넘게 통과시킨 실행은 8/9, 판정 게이트가 90% 이상 거부한 실행은 7/9(KolektorSDD2 시드 1, VisA 시드 0 예외).
- FP32 영상 AP(평균 ± 표본 표준편차, n=3): KolektorSDD2 R18 0.949±0.009 · MBV2 0.955±0.005 · VSS 0.930±0.011,
  VisA 0.931±0.012 · 0.919±0.036 · 0.641±0.014, MVTec AD 0.971±0.010 · 0.976±0.002 · 0.829±0.012.

### 게이트 · 배포 선택 · 보정 방법 추가 분석 (9개 실행, 재학습 없음)

```bash
cd research/ptq_defect
python gate_sweep.py --figure results/seeds/fig_gate_sweep.pdf > results/seeds/gate_sweep.md   # 게이트 문턱 곡선
python review_band.py --exp <실험> [--k 2] > results/seeds/review_band.md                      # A_min ± w 재검사 띠
python deploy_choice.py --exp <실험> > results/seeds/deploy_choice.md                          # 게이트를 통과한 가장 빠른 변환
python lodo.py > results/seeds/lodo.md                                                         # 두 데이터셋에서 k 를 골라 세 번째에서 확인
# 보정 방법 비교: 실행마다(작업 폴더 = <실험>/main, visa, mvtec, seeds/<데이터셋>_s<시드>)
python calib_methods.py --data <데이터> --models-root <작업>/models --results <작업>/results_calib \
    --fp32-predictions <작업>/results --model <모델> --methods entropy percentile
python calib_methods.py ... --results <작업>/results_calib_m --methods entropy_matched
python run_ptq.py analyze --data <데이터> --models-root <작업>/models --results <작업>/results_calib[_m] --min-area <32|8>
python calib_compare.py --exp <실험> > results/seeds/calib_compare.md
```

보정 방법 비교 (`results/seeds/calib_compare.md`, 전부-INT8 27개 모델 × 보정 조건 2)
- Entropy-128: ORT 의 KL 탐색이 양자화 128칸 = 한쪽 64단계(7비트) 격자를 가정. Entropy-맞춤: 텐서마다 실제 uint8 격자에
  맞춤(음수 없는 텐서 512칸, 부호 있는 텐서 256칸 = TensorRT 설정). Percentile: 99.999, 비대칭 범위.
- 활성 범위 상단(MinMax 대비 중앙값)과 테스트 판정 변화(중앙값, 정상/불량 보정):
  MinMax 1.00 · 10/12, Percentile 0.85 · 10/10, Entropy-맞춤 0.50 · 42/33, Entropy-128 0.38–0.44 · 41/37.
- 같은 모델·같은 보정에서 MinMax 대비 판정 변화가 적음/같음/많음: Percentile 30/7/17(부호 검정 p = 0.08),
  Entropy-맞춤 3/0/51, Entropy-128 1/0/53. 해로운 모델은 Percentile 51/54, Entropy 54/54 (MinMax 51/54).
- MVTec AD 시드 1 ResNet18 의 정상 보정 마스크 붕괴는 방법을 바꿔도 남는다(IoU MinMax −43, Percentile −51, Entropy −69pt).
  불량 보정에서는 모든 방법에서 사라진다(최악 MinMax −1.3, Percentile −1.1, Entropy-맞춤 −11.9pt).

### 판정 변화의 방향과 FP32 재판정 (9개 실행, 재학습 없음)

```bash
cd research/ptq_defect
python redecide.py --exp <실험> --figure results/seeds/fig_redecide.pdf > results/seeds/redecide.md
python cascade_timing.py --exp <실험> > results/seeds/cascade_timing.md   # 다른 무거운 작업이 없을 때
```

- 전부-INT8 108개의 시험 판정 변화 1,404건 = 나빠짐 715 + 좋아짐 689 (results.json 의 decision_flips 와 일치).
  시드만 바꾼 FP32 끼리도 시험 판정이 1.8–30.5% 다르다 → "정확도 저하"가 아니라 "승인한 FP32 판정이 넘어가지 않음".
- 재판정(라벨 없음): INT8 출력의 면적 애매도 |log2(L/A_min)| 와 확률 애매도 |p_max − 0.5| 에서 검증 출력의 가장 작은
  q/2 씩을 문턱으로, 둘 중 하나라도 문턱 이하면 FP32 로 다시 판정. q = 10%: 시험 영상 8.7% 재판정,
  변화 1,404 → 199, 나빠짐 715 → 95 (같은 비율 무작위 1,273). 면적만은 같은 예산에서 330, 확률만은 346 이 남는다.
- 결함 보정 INT8 + 재판정 (27개 모델 × 실행, 시드 0 지연): ResNet18 2.22× (변화 74 → 0), MobileNetV2 1.55× (170 → 28),
  CNN + VSS 1.17× (137 → 17).
- 정상 검증 영상만으로 문턱 (결함이 드문 라인): q = 10% 에서 변화 1,404 → 192 (CNN + VSS 514 → 128), 재판정 정상 7.1% ·
  결함 19.5% · 전체 11.4%, 정상 영상 기준 속도 2.28× · 1.61× · 1.18×. 41/108 모델은 덩어리 있는 정상 검증 영상이 5% 미만이라
  면적 문턱을 관측된 가장 큰 면적 여유로 대신했다. INT8 보정은 여전히 결함 영상 16장을 쓴다.
- FP32 기준 모델의 시험 미검 / 오검 (시드 3개 평균): KolektorSDD2 8.5–9.1 / 1.6–5.9%, VisA CNN 29.4–35.2 / 2.6–2.9%,
  MVTec AD CNN 16.4–17.4 / 1.8–2.4%, CNN + VSS 는 VisA 48.8 / 33.3%, MVTec AD 33.3 / 21.9% (라인에 그대로 쓸 수준 아님).
- 실측: 재판정 영상 한 장 = FP32 의 1.35–1.79배 (INT8 → FP32 를 한 프로세스에서 이어 실행, t_INT8 + t_FP32 가정과 3% 안),
  FP32 ResNet18 을 함께 올리면 상주 메모리 약 +210 MB. 측정 컨테이너(2.1 GHz)는 표 1 지연(2.3 GHz)과 다르다.

### VisA · MVTec AD

```bash
# VisA (CC BY 4.0): https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
python research/ptq_defect/prepare_anomaly.py visa VisA exp/visa_data --width 384 --height 288
# MVTec AD (CC BY-NC-SA 4.0): 공식 페이지(양식 제출) 또는 같은 라이선스의 사본.
# 이 실험은 Hugging Face foersben/mvtec-ad 사본(원본 readme·license 포함, 영상 5,354장 · 마스크 1,258장 일치)을 썼다.
# 이 결과는 --legacy-names(예전 파일 이름)로 만들었다. 이 이름은 train/good/016 과 test/good/016 을 같은 이름으로 만들어
# 정상 영상 18장이 같은 폴더 안에서 덮어써졌고, 평가에 쓰인 수는 학습 999 · 검증 338(정상 147 · 결함 191) · 시험 953(정상 514 · 결함 439)장이다.
# 분할 사이 누출은 없다. 새로 만들 때는 이 옵션을 빼면 이름이 겹치지 않는다(수치는 조금 달라진다).
python research/ptq_defect/prepare_anomaly.py mvtec mvtec_anomaly_detection exp/mvtec_data --width 384 --height 384 --legacy-names
# 이후 KolektorSDD2와 같은 pipeline.sh · run_ptq.py. VisA는 결함이 작아 analyze · margin.py · collect_results.py에 최소 면적 8
python research/ptq_defect/run_ptq.py analyze --data exp/visa_data --models-root exp/visa/models --results exp/visa/results --min-area 8
python research/ptq_defect/summarize.py exp/visa/results/results.json > exp/visa/results/summary.md
python research/ptq_defect/stats.py exp/visa/results/results.json --json exp/visa/results/stats.json
python research/ptq_defect/margin.py exp/visa/results unet_resnet18 8
python research/ptq_defect/collect_results.py exp/visa_data exp/visa research/ptq_defect/results/visa --min-area 8
```

## 조건

| 단계 | 조건 | 뜻 |
|---|---|---|
| INT8 보정 (RQ1) | `normal` | 정상 16장 |
| | `natural` | 결함 2 + 정상 14 (학습 분할의 결함 비율) |
| | `balanced` | 결함 8 + 정상 8 |
| | `defect` | 결함 16장 |
| RAMP 민감도 (RQ2) | `probe-normal` | 정상 영상, 정답 없음 → FP32 예측(거의 배경)으로 층 순위 |
| | `probe-defectpred` | 결함 영상, 정답 없음 → FP32 예측으로 결함 타일 선택 |
| | `probe-defectgt` | 결함 영상 + 정답 마스크 |

RAMP는 `normal` 보정의 범위를 공유합니다(앱의 RAMP와 같은 공통 보정).

## 지표

예측 결함 = argmax 마스크의 8-연결 덩어리 중 32px 이상. 정답 덩어리와 겹치면 찾음, 어느 정답과도 겹치지 않으면 오검출.
FP32 대비로는 영상 판정 뒤집힘, 결함 덩어리 추가·삭제, 픽셀 일치율을 셉니다. 게이트는 검증 분할에서, 결과는 시험 분할에서 봅니다.

## 결과 (`results/`, 2026-12-18 실행)

| 파일 | 내용 |
|---|---|
| `summary.md` | 모델 × 변형별 결함 재현율·오검출·AP·IoU·FP32 대비 판정 변화·지연, 게이트 판정 |
| `results.json` | 위 표의 원자료 (검증·시험 분할, 판정 변화 방향, RAMP 층별 민감도) |
| `decisions_<모델>.csv` | 변형별·영상별 판정, 가장 큰 예측 덩어리 면적, 결함 확률 최댓값 |
| `margin_<모델>.json` | 뒤집힌 판정의 FP32→변형 가장 큰 덩어리 면적 |
| `sensitivity_<모델>_<RAMP>.json` | 층별 민감도 (JSD) |
| `split.json`, `trained_<모델>.json`, `best_epoch_<모델>.txt` | 분할 목록, 학습 설정, Best 에폭 |

요점 (시험 1,004장)
- 전체 INT8 12개(3모델 × 보정 4조건)는 모두 픽셀 일치 0.9998 이상이지만 판정이 3~10장 바뀐다. 보정 조건에 따른 일관된 순서는 없다.
- 판정 게이트(검증 분할)는 판정을 나쁘게 만든 19개 변환 중 18개를 거절, 평균 게이트는 18개를 통과시켰다.
- 앱 RAMP는 Clip·Concat·Resize·SS2D에서 INT8 구간이 끊겨 MobileNetV2·CNN+VSS에서 2~3층에 그친다.
- 판정 변화는 CNN 층에서 나오고, CNN+VSS의 SS2D 투영층만 INT8이면 1장만 바뀐다.

예측 마스크(`predictions/*.npz`, 약 38MB)는 저장소에 넣지 않았다. 위 재현 명령으로 다시 만든다.

### VisA (`results/visa/`, 384×288, 최소 면적 8px)

12개 범주를 지도 학습용으로 다시 나눴다(시험 840장 = 결함 420 + 정상 420, 정답 결함 덩어리 1,112개).
결함이 아주 작다: 축소 후 결함 덩어리 면적 중앙값 28px, 52%가 32px 미만, 하위 10%는 1px.
그래서 FP32 재현율 자체가 낮다(ResNet18 387/1112). 변환 비교는 같은 영상의 FP32와 변형을 짝지어 보므로 영향받지 않는다.

- 전체 INT8 12개: 픽셀 일치 0.99962~0.99987인데 판정이 10~22장(1.2~2.6%) 바뀐다. McNemar로는 12개 모두 정확도 변화가 유의하지 않다(p ≥ 0.15).
  그래도 12개 모두 어떤 영상에서는 판정이 나빠졌다(결함 놓침 또는 새 알람).
- 게이트(변형 38개, 해로운 변형 29개): 평균 게이트가 28개를 통과시켰다. 판정 게이트는 4개를 통과시켰다
  (MobileNetV2 RAMP 3개: 각각 알람 1 + 결함 덩어리 1 놓침, ResNet18 RAMP-연결 확장 1개: 판정 변화 없이 덩어리 1 놓침).
  해롭지 않은 9개 중 8개를 판정 게이트가 거부했다. 검증 300장에서 0건이라는 조건은 1% 안팎의 드문 변화까지 막지는 못한다.
- 1스레드 가속: ResNet18 2.7×, MobileNetV2 1.7~1.8×, CNN+VSS 1.2~1.4×.
- 부분 INT8: MobileNetV2는 인코더만 INT8일 때 46장으로, 전체 INT8(14~18장)보다 많이 바뀐다. 디코더만 INT8이면 1장이다.
  KolektorSDD2와 같은 순서다(13 vs 6 vs 0). CNN+VSS는 SS2D 투영층만 INT8이면 4장이다.
- 전체 INT8 판정 변화 176건 중 108건은 FP32·INT8 모두 가장 큰 덩어리가 16px 미만(면적 기준 근처)이다. 나머지도 대부분 65px 이하다.

### MVTec AD (`results/mvtec/`, 384×384, 최소 면적 32px)

15개 범주를 같은 방식으로 다시 나눴다(평가된 시험 953장 = 결함 439 + 정상 514, 정답 결함 덩어리 659개. 분할 목록은 964장이지만 정상 11장이 이름 충돌로 덮어써졌다). 결함 덩어리 면적 중앙값 1,197px.

- 전체 INT8 12개: 판정이 5~26장(0.5~2.7%) 바뀌고, McNemar로는 정확도 변화가 유의하지 않다(p ≥ 0.078). 12개 모두 어떤 영상에서는 판정이 나빠졌다.
- 결함이 커서 픽셀 불일치도 크다(일치 0.9977~0.9996). 평균 게이트가 전체 INT8 12개 중 9개를 거부했다.
  그래도 해로운 변형 33개 중 18개(대부분 RAMP·부분 INT8)는 통과시켰다. 판정 게이트는 33개를 모두 거부했고, 해롭지 않은 5개도 모두 거부했다.
- 1스레드 가속: ResNet18 2.5~2.7×, MobileNetV2 1.8~1.9×, CNN+VSS 1.3×.
- 부분 INT8: 인코더만 INT8일 때 MobileNetV2 45장, ResNet18 17장으로 전체 INT8(16~26장, 5~13장)보다 많이 바뀐다. 세 데이터셋 모두 같은 순서다.
  CNN+VSS는 SS2D 투영층만 INT8이면 3장, CNN 부분은 11~22장이다.
- 전체 INT8 판정 변화 217건 중 94건만 면적 기준 근처(64px 미만)이고, 나머지는 최대 2,206px 덩어리가 생기거나 사라졌다.
- 보정 조건이 정확도를 바꾼 유일한 경우: ResNet18을 정상 영상만으로 보정하면 결함 IoU가 3.0포인트(0.707→0.676), 영상 AP가 1.3포인트 떨어졌다.
  디코더만 INT8인 변형도 같은 수치라 원인은 디코더다. `calib_ranges.py`로 보면 정상 보정의 디코더 범위가 결함 포함 보정보다
  중앙값 3.1~4.1배(최대 7.8배) 좁아 결함 부위 활성값이 잘린다. 다른 8개 모델은 중앙값 1.0~2.4배였다(`results/calibration_ranges.txt`).

