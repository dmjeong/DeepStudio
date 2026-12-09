"""List real OpenVINO devices or try one local INT4 IR on an explicitly selected Intel GPU."""
import argparse
import time
from pathlib import Path


def main():
    import openvino as ov
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, help="로컬 OpenVINO GenAI IR 폴더")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--device", default="GPU")
    args = parser.parse_args()
    core = ov.Core()
    for device in core.available_devices:
        print(device, core.get_property(device, "FULL_DEVICE_NAME"), flush=True)
    if args.model is None and args.image is None:
        return
    if not args.model or not args.image:
        parser.error("--model과 --image를 함께 지정하세요.")
    gpus = [device for device in core.available_devices if device.split(".")[0] == "GPU"]
    if not gpus or (args.device != "GPU" and args.device not in gpus):
        raise SystemExit("요청한 OpenVINO GPU가 보이지 않습니다. Windows 장치 관리자와 Intel 드라이버를 확인하세요.")
    import numpy as np
    import openvino_genai as genai
    from PIL import Image
    with Image.open(args.image) as source:
        pixels = ov.Tensor(np.array(source.convert("RGB"))[None])
    t0 = time.perf_counter()
    pipe = genai.VLMPipeline(str(args.model), args.device)
    print(f"모델 준비 {time.perf_counter()-t0:.2f}초", flush=True)
    t1 = time.perf_counter()
    print(pipe.generate("Briefly describe the image.", image=pixels, max_new_tokens=16))
    print(f"첫 이미지 응답 {time.perf_counter()-t1:.2f}초", flush=True)


if __name__ == "__main__":
    main()
