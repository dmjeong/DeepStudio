# Gemma와 Ministral로 불량 사진 검토하기

**VLM Review**에서 **Gemma 4 E4B Instruct** 또는 **Ministral 3 3B Instruct**를 선택한다. 두 모델 모두 정상·크랙·트레이 파손처럼 지정한 클래스 중 하나를 판정한다. **한 장 검사 시 모델의 관찰 설명도 생성**을 켜면 사진에서 보이는 근거를 한국어로 요청한다. 설명 문장은 별도의 정답으로 학습하거나 검증하지 않는다.

## 처음 실행

1. Windows x64, Python 3.11 x64와 CUDA 12.6 호환 NVIDIA 드라이버가 있는 PC에서 **VLM 환경 준비**를 한 번 누른다. 앱을 Python으로 실행할 때는 저장소에서 `python gui\main.py`를 사용한다. 두 모델은 전용 환경 하나를 공유한다. 새 설치는 `%LOCALAPPDATA%\DeepVisionStudio\vlm-v2`를 사용한다. 전에 설치했던 VLM 환경이 있으면 기존 CUDA 패키지를 재사용한다.
2. 모델을 선택한다. **원본 가중치 폴더**를 비우면 선택한 공식 원본을 처음 사용할 때 다운로드한다. 오프라인 PC에는 아래 표와 같은 버전의 Transformers 원본 폴더 전체를 복사해 지정한다. 학습과 추론은 로컬에서 실행한다.
3. 바로 시험하려면 **학습한 모델 폴더**를 비우고 **원본 모델 시험 클래스**에 `정상, 크랙, 트레이 파손`을 입력한다. **검사 이미지 → 한 장 검사**를 누른다. **그림에서 선택**으로 트레이 가장자리와 칩이 함께 보이는 영역만 잘라 시험할 수 있다.

| 모델 | 공식 원본 | 이미지 한 장 처리량 기본값 |
|---|---|---|
| Gemma 4 E4B Instruct | [Google 고정 버전](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) | 이미지 토큰 최대 280개 |
| Ministral 3 3B Instruct | [Mistral AI BF16 고정 버전](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f) | 긴 변 최대 512픽셀을 기준으로 크기를 맞추고 패치 단위로 정렬 |

두 모델의 가중치 라이선스는 Apache 2.0이다. 재배포 시 해당 라이선스와 고지를 포함한다. [배포 고지](../THIRD_PARTY_NOTICES.md)

## 20GB 학습 PC

**데이터 폴더** 바로 아래에 다음처럼 서로 다른 실물의 사진을 배치한다.

```text
vlm-data/
  train/정상/     train/크랙/     train/트레이 파손/
  val/정상/       val/크랙/       val/트레이 파손/
  test/정상/      test/크랙/      test/트레이 파손/
```

- **확인한 영역 저장**으로 현재 사진에서 선택한 영역을 지정한 분할·클래스 폴더에 저장할 수 있다. 같은 실물의 연속 사진과 잘라 낸 영역을 한 분할에 모은다. 클래스가 10장 안팎이라면 **시험 폴더 평가**의 클래스별 검출 수를 원본 모델과 학습 모델에서 같은 시험 사진으로 비교한다.
- **저장 폴더 → 4비트 어댑터 학습**을 누른다. 한 번에 검사 이미지 한 장과 선택한 정상 기준 사진을 사용한다. 이미지 인코더와 원본 가중치는 고정하고, 언어 모델의 attention에 붙인 rank 8 어댑터를 학습한다. 검증 클래스별 평균 재현율이 가장 높은 에폭을 고르고 동점이면 검증 손실을 비교한다.
- 예시 데이터는 저장소에서 `python example\vlm_review\create_demo.py "%USERPROFILE%\Documents\vlm-demo"`로 만들 수 있다.
- 기존 이미지·라벨은 그대로 쓸 수 있다. 이전 Qwen 어댑터를 사용했던 데이터는 선택한 새 모델로 다시 학습한다.

## 16GB 추론 PC로 옮기기

1. 추론 PC에서도 **VLM 환경 준비**를 누른다. 학습 PC에서 생성한 **model-… 폴더 전체**를 복사한다. 폴더에는 어댑터 가중치, 설정, 클래스 목록·이미지 처리량을 담은 `review.json`과 선택한 정상 기준 이미지가 들어 있다.
2. 학습할 때와 같은 **VLM 모델**을 선택하고 복사한 폴더를 **학습한 모델 폴더**에서 연다. 학습 PC에서 로컬 원본 폴더를 사용했다면 같은 가중치를 추론 PC에도 준비한 뒤 **원본 가중치 폴더**에 새 위치를 지정한다.
3. 추론 정밀도 기본값은 **4비트**다. 같은 어댑터로 8비트도 선택할 수 있다. 완료 로그의 **PyTorch 최대 GPU 예약 메모리**로 두 설정을 비교할 수 있다. 전체 프로세스의 실제 점유량에는 드라이버 등 추가 메모리가 포함된다. 학습한 모델을 열면 저장된 클래스와 이미지 처리량으로 평가한다.
4. **시험 폴더 평가**는 한 번 모델을 열어 여러 사진을 평가하고 파일별 예측을 `predictions.csv`, 클래스별 재현율과 시험 수를 `metrics.json`에 저장한다. **한 장 검사**는 클릭할 때마다 별도로 모델을 연다.

## 세 모델 비교

**VLM Review → Instruct · Reasoning · Inkling 비교**에서 추가 학습 전 모델 세 개에 같은 시험 사진과 클래스 선택지를 준다. 모델은 한 번에 하나만 실행한다. 학습 화면에 선택한 Gemma나 저장한 어댑터는 이 비교에 사용하지 않는다.

1. Windows NVIDIA PC에 [llama.cpp Windows x64 CUDA 배포본](https://github.com/ggml-org/llama.cpp/releases/tag/b12921)에서 예를 들어 CUDA 12.4용 `llama-b12921-bin-win-cuda-12.4-x64.zip`과 `cudart-llama-bin-win-cuda-12.4-x64.zip`을 받아 같은 폴더에 푼다. 비교 화면에서 `llama-server.exe`를 선택한다.
2. **데이터 폴더**에 `test/정상`, `test/크랙`, `test/트레이 파손`처럼 정답별로 폴더를 만든다. **저장 폴더**를 선택한다. **원본 모델 시험 클래스**가 비어 있으면 시험 폴더에 이미지가 있는 클래스들을 사용한다. 정상 기준 사진과 검사 영역 좌표는 선택 사항이다. 좌표는 모든 시험 사진에 똑같이 적용하므로 필요하면 같은 위치·크기의 사진을 준비한다.
3. **미검·오검 집계용 정상 클래스**를 확인하고 **세 모델 비교 시작**을 누른다. 처음에는 지정된 여섯 파일(합계 약 21.5 GB)을 다운로드한다. 검사 요청은 이 PC의 `127.0.0.1`로만 전송된다. 오프라인 PC에서는 아래 여섯 파일을 **같은 폴더**에 넣어 **로컬 GGUF 폴더**로 지정한다. 원본 파일 이름을 유지한다.

| 모델 및 고정 배포본 | 모델 파일 | 이미지 처리 파일 |
|---|---|---|
| [Ministral 3 3B Instruct Q8](https://huggingface.co/lmstudio-community/Ministral-3-3B-Instruct-2512-GGUF/tree/94b49547f1931930f002226bc0a68b5f10a4ee25) | `Ministral-3-3B-Instruct-2512-Q8_0.gguf` | `mmproj-Ministral-3-3B-Instruct-2512-F16.gguf` |
| [Ministral 3 3B Reasoning Q8](https://huggingface.co/lmstudio-community/Ministral-3-3B-Reasoning-2512-GGUF/tree/1085e1f5fa56a37c1617bb55fc0d89cd1f5f94b5) | `Ministral-3-3B-Reasoning-2512-Q8_0.gguf` | `mmproj-Ministral-3-3B-Reasoning-2512-F16.gguf` |
| [Inkling 2 Mini Q2_K](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF/tree/ad66863fd3b7f3236c0b7a0862412c9e00f78a6e) | `Inkling-2-Mini-Q2_K.gguf` | `mmproj-Inkling-2-Mini-f16.gguf` |

**결과 읽기**

- 두 Ministral의 정밀도를 같게 맞췄고 Inkling은 16GB GPU에서 시험할 수 있도록 Q2_K를 선택했다. 이 비교는 이 세 배포 설정에서의 성능을 측정한다. 세 모델 모두 문맥 8192토큰, 답변 최대 2048토큰, temperature 0, seed 42이며 최종 답변의 클래스 코드만 채점한다. 기준을 정한 뒤 세 모델 모두에 같은 사진과 선택지를 사용한다.
- **미검**은 불량을 정상으로 통과시킨 수이고 **오검**은 정상을 불량으로 판정한 수다. 다른 불량 종류로 판정한 경우 해당 클래스의 정답 수가 줄어든다. 판독 보류·잘린 답·형식 오류도 따로 표시하고 정확도 분모에 포함한다. 실행 실패로 미평가한 사진은 빈칸으로 남으므로 세 행 모두 완료인지 확인한다.
- **장당 시간**은 한 번 워밍업한 뒤 같은 PC에 이미지 요청을 보내고 최종 답을 받을 때까지다. 이미지 처리, 모델의 추론과 답변 생성이 포함된다. 파일 읽기·PNG 인코딩·모델 다운로드와 로드는 제외한다. **GPU 메모리**는 NVIDIA 드라이버가 보고하는 카드 전체 사용량을 0.5초마다 읽은 최댓값이다. 다른 프로그램의 점유량도 포함되며 조회할 수 없으면 빈칸이다. 12GB 사용을 강제하는 설정은 아니다.
- 결과 폴더의 `predictions.csv`에서 이미지별 정답과 세 모델의 답을 한 줄로 비교할 수 있다. `metrics.json`에는 클래스별 정답 수·평가 수, 입력 해시, 측정 조건이 들어간다. 중단하거나 일부 모델이 실패하면 완료한 모델의 결과를 보존한다.
