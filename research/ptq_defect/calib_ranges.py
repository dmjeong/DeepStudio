"""보정 조건에 따라 INT8 활성값 범위가 어떻게 달라지는지 비교한다 (RQ1 보충).

사용법:
    python calib_ranges.py <results>/<모델> [기준조건=normal] [비교조건 ...]

예) python calib_ranges.py exp/mvtec/results/unet_resnet18 normal balanced defect

각 INT8 모델(QDQ)에서 활성값 QuantizeLinear의 스케일(= 보정 범위 / 255)을 텐서별로 읽고,
'비교 조건 스케일 / 기준 조건 스케일' 비율이 큰 텐서를 보여 준다.
비율이 5라면 기준 조건(예: 정상 영상만)의 범위가 5배 좁다는 뜻이다. 그 텐서에서 결함 부위처럼
큰 활성값은 잘린다(포화). MVTec AD ResNet18에서 정상 보정의 디코더 범위가 5.8~7.8배 좁았고,
그 모델만 결함 IoU가 3.0포인트 떨어졌다.
"""
import sys
from pathlib import Path

import onnx
from onnx import numpy_helper


def activation_scales(path):
    """텐서 이름 → 활성값 양자화 스케일 (텐서 단위 스케일만; 채널별 가중치 스케일은 제외)."""
    model = onnx.load(str(path))
    init = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    scales = {}
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear" and node.input[1] in init:
            s = init[node.input[1]]
            if s.size == 1:
                scales[node.input[0]] = float(s)
    return scales


def main():
    model_dir = Path(sys.argv[1])
    base = sys.argv[2] if len(sys.argv) > 2 else "normal"
    others = sys.argv[3:] or ["natural", "balanced", "defect"]
    ref = activation_scales(model_dir / f"int8_{base}" / "model.onnx")
    print(f"# {model_dir.name}: 활성값 범위 비율 (조건 / {base}), 큰 순서 3개와 디코더 중앙값")
    for other in others:
        cur = activation_scales(model_dir / f"int8_{other}" / "model.onnx")
        ratios = sorted(((cur[k] / ref[k], k) for k in ref if k in cur), reverse=True)
        # 디코더 = 인코더(/backbone, /stem, /enc, /encoder) 밖의 텐서
        dec = sorted(r for r, k in ratios if not k.startswith(("/backbone", "/stem", "/enc", "/pool")))
        median = dec[len(dec) // 2] if dec else float("nan")
        top = ", ".join(f"{k} {r:.2f}" for r, k in ratios[:3])
        print(f"{other:9s} 디코더 중앙값 {median:.2f} | 최대: {top}")


if __name__ == "__main__":
    main()
