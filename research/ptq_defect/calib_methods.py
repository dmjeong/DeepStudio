"""보정 방법 비교: MinMax 대신 Entropy · Percentile 로 같은 모델을 INT8 로 바꿔, 판정 변화가 남는지 본다.

사용법 (research/ptq_defect 에서, 실행 하나 = 데이터셋 하나 × 시드 하나):
    python calib_methods.py --data <prepare 출력> --models-root <작업>/models --results <작업>/results_calib \
        --fp32-predictions <작업>/results --model unet_resnet18 [--methods entropy percentile] [--calibs normal defect]

  · 앱의 변환(export.quantize_onnx.quantize_segment)을 그대로 쓰고, ONNX Runtime 의 quantize_static 호출만 감싸
    calibrate_method 를 바꾼다. 앱 코드는 건드리지 않는다.
  · 결과는 기본 실험과 섞이지 않게 별도 폴더(results_calib)에 둔다. FP32 예측은 기본 실험의 것을 링크해 다시 돌리지 않는다.
  · 변형 이름: int8ent_<조건>, int8entm_<조건>, int8pct_<조건>  (기본 실험의 int8_<조건> 은 MinMax)
  · Entropy (entropy): 히스토그램 2048칸 · 양자화 128칸 (ORT 기본 128/128 은 MinMax 와 같아진다)
      ORT 의 KL 탐색은 (-t, t) 전체를 양자화 칸 수로 나눠 흉내 내므로, 128칸이면 한쪽에 64단계 = 7비트 격자로
      손실을 계산한다 → 실제 uint8 보다 거친 격자를 가정해 문턱을 지나치게 낮춘다(상단을 잘라낸다).
  · Entropy, 격자 맞춤 (entropy_matched): KL 이 흉내 내는 격자를 실제 uint8 격자에 텐서마다 맞춘다.
      음수가 없는 텐서(ReLU 뒤, 영점 0 → 한쪽 256단계)는 512칸, 부호 있는 텐서(영점≈128 → 한쪽 128단계)는 256칸
      (부호 있는 쪽 256칸 = TensorRT 의 |x| 히스토그램 · 128칸과 같은 설정)
    Percentile: 99.999 백분위, 범위는 비대칭 (활성값이 uint8 이므로)

    FP32 ──quantize_segment(calibrate_method=…)──▶ INT8 ──run_ptq eval──▶ predictions/*.npz ──run_ptq analyze──▶ results.json
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ptq  # noqa: E402  (gui/·python/ 를 sys.path 에 넣는다)

TAGS = {"entropy": "ent", "entropy_matched": "entm", "percentile": "pct"}


def patch_calibration(method):
    """onnxruntime.quantization.quantize_static 을 감싸 보정 방법만 바꾼다.
    quantize_segment · quantize_dense 는 함수 안에서 import 하므로 모듈 속성을 바꾸면 그대로 적용된다."""
    import onnxruntime.quantization as q
    original = getattr(q, "_original_quantize_static", q.quantize_static)
    q._original_quantize_static = original
    chosen = {"entropy": q.CalibrationMethod.Entropy, "entropy_matched": q.CalibrationMethod.Entropy,
              "percentile": q.CalibrationMethod.Percentile}[method]

    # ORT 의 Entropy 기본값(히스토그램 128칸, 양자화 128칸)은 고를 문턱이 하나뿐이라 MinMax 와 똑같은 범위를 낸다
    # (114개 텐서 모두 같음을 확인). TensorRT 와 같은 2048칸 히스토그램 · 128칸 양자화로 문턱을 찾게 한다.
    # quantize_static 은 이 두 값을 넘기지 않으므로 그 안에서 부르는 create_calibrator 를 감싼다.
    import importlib
    qq = importlib.import_module("onnxruntime.quantization.quantize")   # 패키지의 quantize 함수가 아니라 모듈
    original_calibrator = getattr(qq, "_original_create_calibrator", qq.create_calibrator)
    qq._original_create_calibrator = original_calibrator

    def create_calibrator(*args, **kwargs):
        options = dict(kwargs.get("extra_options") or {})
        if method in ("entropy", "entropy_matched"):
            options.setdefault("num_bins", 2048)
            options.setdefault("num_quantized_bins", 128)   # entropy_matched 는 아래에서 텐서마다 덮어쓴다
        kwargs["extra_options"] = options
        return original_calibrator(*args, **kwargs)

    qq.create_calibrator = create_calibrator

    # 격자 맞춤: KL 문턱 탐색에 넘기는 양자화 칸 수를 텐서마다 실제 uint8 격자에 맞춘다.
    #   histogram = (hist, edges, min, max, threshold) — min ≥ 0 이면 음수 쪽이 비어 있는 텐서
    #
    #   실제 격자            (-t ─────── 0 ─────── t)      KL 이 흉내 내는 칸 수
    #   부호 있음 (영점≈128)    128단계 │ 128단계         256  (한쪽 128)
    #   음수 없음 (영점 0)         없음 │ 256단계         512  (한쪽 256)
    from onnxruntime.quantization.calibrate import HistogramCollector
    original_threshold = getattr(HistogramCollector, "_original_get_entropy_threshold",
                                 HistogramCollector.get_entropy_threshold)
    HistogramCollector._original_get_entropy_threshold = original_threshold
    if method == "entropy_matched":
        def get_entropy_threshold(self, histogram, num_quantized_bins):
            one_sided = float(histogram[2]) >= 0.0
            return original_threshold(self, histogram, 512 if one_sided else 256)
        HistogramCollector.get_entropy_threshold = get_entropy_threshold
    else:
        HistogramCollector.get_entropy_threshold = original_threshold

    def quantize_static(*args, **kwargs):
        kwargs["calibrate_method"] = chosen
        extra = dict(kwargs.get("extra_options") or {})
        extra.pop("CalibStridedMinMax", None)          # MinMax 전용 옵션
        # 활성값은 uint8(비대칭)이므로 범위도 비대칭으로 잡는다. ORT Percentile 의 기본은 대칭이라
        # ReLU 뒤의 음이 아닌 값에 코드 절반을 버린다 → 공정한 비교를 위해 끈다.
        extra["CalibTensorRangeSymmetric"] = False
        kwargs["extra_options"] = extra
        kwargs.pop("calibration_cache_path", None)     # MinMax 범위 캐시 — 다른 방법과 섞이지 않게
        print(f"  quantize_static: calibrate_method={chosen}", flush=True)   # 감싼 함수가 실제로 불렸는지 기록
        return original(*args, **kwargs)

    q.quantize_static = quantize_static


def convert(args, method, calib):
    from export.quantize_onnx import quantize_segment
    name = f"int8{TAGS[method]}_{calib}"
    target = args.results / args.model / name / "model.json"
    if target.is_file():
        return name
    if target.parent.exists():
        shutil.rmtree(target.parent)
    target.parent.mkdir(parents=True)
    patch_calibration(method)
    started = time.perf_counter()
    quantize_segment(args.models_root / args.model / "fp32" / "model.json", args.data / "calib" / calib, count=16,
                     output_json=target, benchmark_only=True, log=lambda m: None)
    print(f"{args.model} {name}: {time.perf_counter() - started:.0f}s", flush=True)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True, help="이 비교 전용 결과 폴더")
    ap.add_argument("--fp32-predictions", type=Path, required=True, help="기본 실험의 results 폴더 (fp32.npz 를 링크)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--methods", nargs="+", default=["entropy", "percentile"],
                    choices=sorted(TAGS))
    ap.add_argument("--calibs", nargs="+", default=["normal", "defect"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    # 1) FP32 예측은 기본 실험 것을 링크 (같은 모델·같은 영상이라 다시 돌릴 필요가 없다)
    pred = args.results / args.model / "predictions"
    pred.mkdir(parents=True, exist_ok=True)
    src = args.fp32_predictions / args.model / "predictions" / "fp32.npz"
    if not (pred / "fp32.npz").exists():
        os.symlink(src.resolve(), pred / "fp32.npz")

    # 2) 보정 방법 × 조건마다 변환 (각 변환은 새 프로세스에서 — 감싼 함수가 다음 변환에 남지 않게)
    for method in args.methods:
        for calib in args.calibs:
            convert(args, method, calib)

    # 3) 평가: run_ptq eval 은 results/<model>/*/model.json 을 모두 돈다 (fp32 는 링크가 있어 건너뜀)
    eval_args = argparse.Namespace(results=args.results, models_root=args.models_root, model=args.model,
                                   data=args.data, threads=args.threads, force=False)
    run_ptq.stage_eval(eval_args)


if __name__ == "__main__":
    main()
