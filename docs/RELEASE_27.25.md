# Qwen3.5-9B로 검사 영상 학습·검토하기

이 문서는 27.25 버전용입니다. 32.37부터 제공하는 Gemma와 Ministral의 설치·학습·추론 방법은 [현재 VLM 사용 안내](VLM_REVIEW.md)를 참고하세요.

## Windows에서 시작

1. Deep Vision Studio에서 왼쪽 **VLM Review → VLM 환경 준비**를 누른다. Windows x64, Python 3.11 x64, NVIDIA GPU 및 CUDA 12.6과 호환되는 드라이버가 필요하다. 앱은 기존 VLM 환경, PyCharm 등 앱을 실행한 Python, Windows에 설치된 Python을 차례로 확인한다. 자동으로 찾지 못하면 **python.exe 선택**으로 설치된 Python 3.11 x64를 지정한다. 3.11이 없다면 공식 페이지의 **Windows installer (64-bit)**로 한 번 설치한 후 **VLM 환경 준비**를 다시 누른다. [Python 3.11 설치 파일](https://www.python.org/downloads/release/python-3119/) 전용 환경은 사용자 계정의 `%LOCALAPPDATA%\DeepVisionStudio\qwen35-v1`에 설치된다.
2. **데이터 폴더**와 **저장 폴더**를 고른다. 클래스별 이미지가 있는 기존 분류 프로젝트는 데이터 경로를 자동으로 채운다. 분할 프로젝트는 검토 전용 데이터를 별도로 저장한다.
3. 아래 구조로 검사할 칩·트레이 영역 이미지를 넣는다. 또는 **Dataset → 이미지 우클릭 → VLM으로 이 이미지 검토 → 그림에서 선택**으로 원본에서 사각형을 지정한다. 분할(train/val/test)과 사람이 확인한 클래스 이름을 입력한 뒤 **확인한 영역 저장**을 누른다. 원본 사진과 기존 분할 마스크는 그대로 둔다.

   ```text
   vlm-data/
     train/정상/         train/크랙/         train/트레이 파손/
     val/정상/           val/크랙/           val/트레이 파손/
     test/정상/          test/크랙/          test/트레이 파손/
   ```

4. **정상 기준 이미지**에는 같은 위치·배율에서 자른 양품을 선택할 수 있다. 사용하면 학습된 모델 폴더에 이 이미지의 RGB 사본도 저장되어 시험 때 자동으로 사용된다. 로트·원본 사진 단위로 분할한다. 앱에서 자른 동일 원본의 영역과 내용이 같은 이미지는 학습·검증·시험 분할을 넘나들 수 없다.
5. **4비트 어댑터 학습**을 누른다. 처음에는 공식 가중치 다운로드 시간이 필요하다. 오프라인이라면 미리 받은 공식 Transformers 모델 폴더(원본 가중치, 설정, 토크나이저, 이미지 프로세서, 채팅 템플릿 포함)를 **원본 가중치 폴더**에서 고른다. 공식 기본 모델의 리비전은 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`이다. 경로로 지정한 원본 폴더는 학습 뒤에도 같은 위치에 둔다. 학습은 원본 체크포인트와 양자화용 GPU 메모리를 사용하므로 GGUF 파일이나 OpenVINO IR을 선택할 수 없다.
6. 학습 완료 시 **학습한 모델 폴더**가 자동 선택된다. **테스트 가중치 정밀도**에서 8 또는 4를 고르고 **시험 폴더 평가**를 누른다. 시험 폴더는 모델을 한 번 로드한 뒤 순서대로 평가한다. 한 장 검사는 클릭할 때마다 별도의 작업으로 모델을 로드한다. 각 실행마다 저장 폴더에 새 결과가 생긴다. `predictions.csv`에는 파일별 정답과 예측, `metrics.json`에는 정확도·클래스별 재현율·평가 개수가 기록된다. 어댑터 선택을 비우면 같은 시험 폴더에서 원본 모델도 평가할 수 있다.
7. 새 영상 한 장은 **검사 이미지 → 한 장 검사**로 시험한다. **그림에서 선택**은 원본 좌표의 직사각형을 잘라 모델 입력으로 사용한다. 정상 기준 영상은 별도로 잘라 준비한다. 한 장 검사의 관찰 설명은 선택 사항이며, 사람이 확인한 클래스만 데이터에 저장한다.

## 예시 영상으로 먼저 확인

저장소 루트에서 아래 명령을 실행하면 정상·칩 크랙·트레이 파손 합성 이미지가 생성된다. 클래스당 학습 4장, 검증 2장, 시험 2장이다. 생성한 폴더를 **데이터 폴더**에서 선택하면 된다. 예시 영상은 기능 확인용이다.

```bat
py -3.11 example\qwen_vlm\create_demo.py "%USERPROFILE%\Documents\qwen-demo"
```

## 모델과 학습 범위

학습 대상은 이미지(선택적 정상 기준 + 검사 영역)의 클래스다. 2~26개 클래스 중 하나를 다음 토큰 점수로 선택하며 정답에 대한 교차 엔트로피로 언어부 어댑터를 학습한다. 마스크 생성이나 설명 문장에 대한 지도학습은 이 경로의 출력이 아니다. 설명을 켜면 별도의 생성 요청으로 확인할 시각적 근거를 제안한다.

학습 기본값은 NF4 QLoRA, LoRA rank 8, 이미지 한 쌍씩 처리, 누적 4, 학습률 0.0001, 3에폭이다. 이미지 해상도는 종횡비를 유지하면서 사진당 512² 픽셀 예산으로 제한한다. VRAM 부족 시 먼저 384 또는 256을 선택한다. 미세 결함은 원본에서 후보 영역을 먼저 자르면 더 많은 픽셀을 유지할 수 있다. 모델 선택에는 검증 클래스별 재현율 평균을 사용하며 동점이면 검증 손실이 낮은 에폭을 저장한다. 검증 또는 시험에 이미지가 0장인 클래스는 평균에서 제외한다. 결과 폴더의 `review.json`에는 학습 이력, 최적 에폭, 학습 중 PyTorch가 할당한 최고 GPU 메모리가 기록된다.

`Qwen/Qwen3.5-9B` 원본 가중치는 [Apache-2.0](https://huggingface.co/Qwen/Qwen3.5-9B)이다. 설치·최초 가중치 다운로드에는 네트워크가 필요하며, 이미지와 학습 결과는 로컬에서 처리한다.

## Intel HD/UHD 630 또는 Iris Plus 650

위의 학습과 4·8비트 시험 버튼은 NVIDIA CUDA용이다. Intel의 Gen9 내장 그래픽은 별도의 OpenVINO 추론 경로로 살펴볼 수 있다. 장치가 열거되는지와 9B 그래프가 실제로 컴파일되고 이미지에 답하는지는 따로 확인해야 한다. [Intel 레거시 GPU 목록](https://dgpu-docs.intel.com/legacy/supported-hardware/legacy-gpus.html) · [OpenVINO GPU 플러그인](https://github.com/openvinotoolkit/openvino/blob/master/src/plugins/intel_gpu/README.md)

선택적 하드웨어 확인에 OpenVINO가 설치된 Python을 사용한다. 다음 명령은 저장소 루트에서 실행한다.

```bat
python python\vlm_review\intel_probe.py
```

실제 모델 시험은 별도의 Python 환경에 OpenVINO와 OpenVINO GenAI 2026.4 이상, Pillow를 준비하고 [Intel의 9B INT4 IR](https://huggingface.co/OpenVINO/Qwen3.5-9B-int4-ov)을 로컬 폴더에 내려받은 뒤 실행한다. 기본 모델을 시험하며 학습한 PEFT 어댑터는 이 진단에 포함되지 않는다. 장치가 여러 개면 첫 명령이 표시한 GPU.0 등의 장치명을 지정한다.

```bat
python python\vlm_review\intel_probe.py --device GPU --model "D:\models\Qwen3.5-9B-int4-ov" --image "D:\inspect\chip.png"
```

기본 모델 학습·시험의 실제 GPU 메모리와 시간은 대상 장비에서 확인한다. 630/650의 Qwen3.5-9B 하드웨어 결과 및 Windows 20GB에서의 최대 메모리는 미측정이다.
