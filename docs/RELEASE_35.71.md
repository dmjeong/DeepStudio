# 35.71 — DINOv3 ViT-B/16 공식 .pth로 분할 학습

**학습 → 분할 → DINOv3 ViT-B/16 → DINOv3 공식 백본 또는 Studio 체크포인트로 시작**에서 승인받아 내려받은 `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`를 선택합니다. 이름을 바꾸거나 변환할 필요가 없습니다. [Meta 공식 백본 목록](https://github.com/facebookresearch/dinov3#pretrained-models)

로더가 Meta의 결합된 어텐션 가중치와 바이어스를 앱의 세 연산에 맞게 나누고, 레지스터 토큰과 블록별 가중치를 복원합니다. 1채널 프로젝트는 공식 3채널 가중치를 읽은 뒤 첫 합성곱을 변환합니다. Hugging Face의 `model.safetensors`도 선택할 수 있습니다.

공식 백본으로 검사용 마스크를 처음 학습한 뒤, 이후 추론·내보내기에는 저장된 Studio 분할 체크포인트(`.pt`)를 사용하세요.
