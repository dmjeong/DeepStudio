"""Independent alignment workspaces; no generated files live under the job cache."""
from datetime import datetime
import csv
import json
import math
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np

from runtime.point_alignment import alignment, contract, decode, input_tensor, read_image


def predictor(payload):
    model = Path(payload["model"])
    if not model.is_file():
        raise ValueError("정렬 학습의 best.pt, 배포 JSON 또는 .dvsenc 파일을 선택하세요.")
    if model.suffix.lower() == ".pt":
        import torch
        from models.rf_keypoints import load, predictions

        net, cfg = load(model)

        @torch.no_grad()
        def infer(x):
            out = net(torch.from_numpy(x))
            return predictions(out["pred_logits"], out["pred_keypoints"]).numpy()
    else:
        from export.align_onnx import cpu_session
        from export.model_crypto import load_package, read_key, safe_name
        if model.suffix.lower() == ".dvsenc":
            if not payload.get("key"):
                raise ValueError("암호화 모델에 해당하는 .key 파일을 선택하세요.")
            cfg, graphs = load_package(model, read_key(payload["key"]))
            graph = graphs[cfg["model_path"]]
        elif model.suffix.lower() == ".json":
            cfg = json.loads(model.read_text(encoding="utf-8-sig"))
            contract(cfg)
            graph = str(model.with_name(safe_name(cfg["model_path"])))
        else:
            raise ValueError("정렬 모델의 .pt, .json 또는 .dvsenc 파일을 선택하세요.")
        contract(cfg)
        session = cpu_session(graph, payload.get("threads", 2), cfg.get("optimization", "all"))

        def infer(x):
            return session.run(["locations"], {"images": x})[0]

    cfg.update(score=payload["score"], tolerance=payload["tolerance"])
    contract(cfg)

    def run(file):
        image = read_image(file)
        if image.shape[:2] != (cfg["height"], cfg["width"]):
            raise ValueError(f"기준 영상과 같은 크기({cfg['width']}×{cfg['height']})의 ROI가 필요합니다.")
        return decode(infer(input_tensor(image, cfg["input_size"])[None]), cfg), image
    return cfg, run


def _evaluate(payload, folder, check, log):
    from train.train_alignment import examples
    cfg, run = predictor(payload)
    rows, _, _ = examples(payload["manifest"], ("test",), config=cfg)
    errors, dx, dy, angles = [], [], [], []
    held = 0
    with (folder / "test.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "point", "true_x", "true_y", "x", "y", "score", "error_px",
                         "status", "dx", "dy", "angle_deg", "rmse_px", "dx_error", "dy_error", "angle_error"])
        for src, labels, digest in rows["test"]:
            check()
            if digest in cfg.get("training_hashes", ()):
                raise ValueError(f"학습 또는 검증에 사용된 파일입니다. {src.name}")
            result, _ = run(src)
            pose = result["pose"]
            truth = alignment(cfg["reference"], labels, [True] * len(labels), cfg["tolerance"])
            deviations = [""] * 3
            if pose and truth:
                dx.append(abs(pose["dx"] - truth["dx"]))
                dy.append(abs(pose["dy"] - truth["dy"]))
                angles.append(abs((pose["angle"] - truth["angle"] + 180) % 360 - 180))
                deviations = [dx[-1], dy[-1], angles[-1]]
            if not pose:
                held += 1
            for i, ((x, y, score), (u, v)) in enumerate(zip(result["points"], labels), 1):
                errors.append(math.hypot(x - u, y - v))
                writer.writerow([src.name, i, u, v, x, y, score, errors[-1], result["reason"] or "OK",
                                 *((pose or {}).get(k, "") for k in ("dx", "dy", "angle", "rmse")), *deviations])
    summary = (f"Test {len(rows['test'])}장 · 보류 {held}장 · 전체 점 평균 {np.mean(errors):.2f} px · "
               f"p95 {np.percentile(errors, 95):.2f} px")
    if angles:
        summary += (f" · 비교 가능 {len(dx)}장 평균 절대 오차 X {np.mean(dx):.2f} px "
                    f"Y {np.mean(dy):.2f} px θ {np.mean(angles):.3f}°")
    log(summary)
    return {"message": summary}


def job(context, payload):
    import torch
    torch.set_num_threads(min(32, payload.get("threads", 2)))
    action = payload["action"]

    def check():
        if context.cancelled():
            raise InterruptedError()
        return False

    def log(message):
        context.emit("log_message", [message])

    if not (0 <= payload["score"] <= 1 and 0 < payload["tolerance"] <= 10000):
        raise ValueError("점수는 0~1, 오차는 0 초과 10000픽셀 이하로 입력하세요.")
    if action == "infer":
        _, run = predictor(payload)
        result, _ = run(payload["image"])
        return {"status": "completed", "output": result}
    root = Path(payload["manifest"]).resolve().parent / "alignment-runs"
    root.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=root))
    try:
        check()
        if action == "train":
            from train.train_alignment import train
            result = train(payload, folder, check, log)
        elif action == "export":
            from export.align_onnx import export
            result = export(payload, folder, check, log)
        elif action == "test":
            result = _evaluate(payload, folder, check, log)
        elif action == "rectify":
            _, run = predictor(payload)
            result, image = run(payload["image"])
            if not result["pose"]:
                raise ValueError("정렬 보류 · " + result["reason"])
            inverse = np.asarray(result["pose"]["inverse"])
            # OpenCV samples pixel centers at integer coordinates.
            inverse[:, 2] += inverse[:, :2] @ np.array([.5, .5]) - .5
            aligned = cv2.warpAffine(image, inverse, image.shape[:2][::-1])
            cv2.imencode(".png", aligned)[1].tofile(str(folder / "aligned.png"))
            result["message"] = "정렬 영상 저장 완료"
        else:
            raise ValueError("알 수 없는 정렬 작업입니다.")
    except InterruptedError:
        shutil.rmtree(folder)
        return {"status": "cancelled", "output": {}}
    except Exception:
        shutil.rmtree(folder)
        raise
    return {"status": "completed", "output": {**result, "folder": str(folder)}}
