"""Inspect a saved Best with the normal desktop preprocessing and inference path."""
from pathlib import Path
import re
from time import perf_counter

from webapp.storage import digest, restore_project
from .experiment_eval import _load, _sources


def sample_layers(model):
    import torch

    if not isinstance(model, torch.nn.Module):
        return []
    spatial = [(name, layer) for name, layer in model.named_modules()
               if name and isinstance(layer, torch.nn.Conv2d)]
    blocks = [(name, layer) for name, layer in model.named_modules()
              if re.search(r"(?:^|\.)blocks\.\d+$", name)]

    def spaced(rows, n):
        count = min(n, len(rows))
        return [rows[round(i * (len(rows)-1) / max(1, count-1))] for i in range(count)]
    chosen = spaced(spatial, 5 if blocks else 8) + spaced(blocks, 3)
    return list(dict(chosen).items())


def spatial_tensor(output, input_size, patch_size):
    """Never square-root an arbitrary token count. Accept only identifiable grids."""
    if output.ndim == 4:
        return output.float().abs().mean(dim=1), 0
    if output.ndim != 3 or not input_size or not patch_size:
        return None, 0
    h, w = [(d + patch_size - 1) // patch_size for d in input_size]
    skip = output.shape[1] - h*w
    if skip not in (0, 1, 5):
        return None, 0
    return output[:, skip:].float().abs().mean(dim=-1).reshape(-1, h, w), skip


def feature_inspection(context, payload):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from dataset.center_crop import center_crop_box
    from dataset.loaders import patch_origins, scaled_size
    from dataset.opencv_preprocess import read_image

    project = restore_project(payload["project"])
    checkpoint, _, _ = _sources(project, {"selected": [payload["source"]]})[0]
    image = Path(payload["image"])
    tile_index = payload.get("tile", 0)
    if type(tile_index) is not int or tile_index < 0 or not image.is_absolute() or not image.is_file():
        raise ValueError("원본 파일과 0 이상의 패치 번호가 필요합니다.")
    identity = digest(image)
    engine = _load(checkpoint, None, 1)
    engine.prepare()
    model = getattr(engine, "model", None)
    upstream = getattr(engine, "_upstream_model", None)
    if upstream is not None:
        model = getattr(upstream, "model", upstream)
    selected = sample_layers(model)
    patch_size = next((v for m in model.modules() if type(v := getattr(m, "patch_size", None)) is int and v > 0), 0
                      ) if isinstance(model, torch.nn.Module) else 0
    saved, handles = {}, []
    cursor, batch_index, input_shape = 0, -1, ()

    def before(_module, args):
        nonlocal cursor, batch_index, input_shape
        if context.cancelled():
            raise InterruptedError("레이어 분석 취소")
        batch_index = -1
        if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 4:
            return
        batch = args[0].shape[0]
        if cursor <= tile_index < cursor + batch:
            batch_index = tile_index - cursor
            input_shape = tuple(args[0].shape[2:])
        cursor += batch

    def observe(name):
        def hook(module, inputs, output):
            if batch_index < 0 or name in saved or not isinstance(output, torch.Tensor) or output.ndim not in (3, 4):
                return
            if batch_index >= output.shape[0]:
                return
            feature, prefix = spatial_tensor(output[batch_index:batch_index+1].detach(), input_shape, patch_size)
            if feature is not None:
                summary = torch.nn.functional.interpolate(feature.unsqueeze(1), (192, 192), mode="bilinear",
                                                          align_corners=False)[0, 0].cpu().numpy()
                saved[name] = (summary, list(output.shape[1:]), prefix)
        return hook

    start = perf_counter()
    try:
        if selected:
            handles.append(model.register_forward_pre_hook(before))
            for name, module in selected:
                handles.append(module.register_forward_hook(observe(name)))
        prediction = engine.infer(str(image))
    finally:
        for handle in handles:
            handle.remove()
    if context.cancelled():
        return {"status": "cancelled"}
    if prediction.status != "ok":
        raise ValueError(prediction.error or "선택한 원본의 추론 실패")
    if digest(image) != identity:
        raise ValueError("분석 중 원본이 변경되었습니다.")
    picture = read_image(str(image), 3)
    h, w = picture.shape[:2]
    x0, y0, x1, y1 = center_crop_box((w, h), getattr(engine, "_center_crop", None))
    region = picture[y0:y1, x0:x1]
    top, bottom, left, right = 0, y1-y0, 0, x1-x0
    tiling = getattr(engine, "_tiling", None)
    location, pad = (0, 0), (0, 0)
    count = 1
    if tiling:
        ih, iw = region.shape[:2]
        sw, sh = scaled_size(iw, ih, float(tiling.get("scale", 1.0)))
        if getattr(engine, "_patch_run", "") in ("tiles", "tiles_after_oom"):
            side = int(tiling["tile"])
            stride = side - int(tiling.get("overlap", side//4))
            origins = [(x, y) for y in patch_origins(max(sh, side), side, stride)
                       for x in patch_origins(max(sw, side), side, stride)]
            count = len(origins)
            if tile_index >= count:
                raise ValueError(f"이 영상은 패치가 {count}개입니다.")
            x, y = location = origins[tile_index]
            pad = (max(0, x+side-sw), max(0, y+side-sh))
            top, bottom = round(y*ih/sh), min(ih, round((y+side)*ih/sh))
            left, right = round(x*iw/sw), min(iw, round((x+side)*iw/sw))
            region = region[top:bottom, left:right]
        elif input_shape:
            pad = (max(0, input_shape[1]-sw), max(0, input_shape[0]-sh))
    elif input_shape and getattr(model, "original_size_region", None) is not None:
        pad = (max(0, input_shape[1]-region.shape[1]), max(0, input_shape[0]-region.shape[0]))
    if tile_index >= count:
        raise ValueError("이 체크포인트는 해당 입력을 한 번에 처리합니다. 패치 1을 선택하세요.")
    directory = context.directory / "features"
    directory.mkdir()
    previews = []

    def save(title, data, note):
        path = directory / f"{len(previews)}.png"
        im = Image.fromarray(data)
        im.thumbnail((420, 420))
        im.save(path)
        previews.append({"title": title, "path": str(path), "note": note})

    save("원본 영역", region, f"원본 좌표 ({x0+left}, {y0+top}) ~ ({x0+right}, {y0+bottom})")
    diagnostic = []
    details = prediction.details or {}
    if upstream is not None:
        diagnostic.append("외부 모델의 내부 리사이즈·여백은 원본 좌표와 일치하지 않을 수 있습니다.")
    if project.task == "segment":
        from core.segmentation_evaluation import load_segmentation_target
        from core.spatial_preview import segmentation_preview

        names = list(project.data.class_names)
        labels = getattr(engine, "_current_label_map", None)
        if list(details.get("class_names", [])) != names:
            raise ValueError("현재 클래스 순서와 학습 시 클래스 순서가 다릅니다.")
        target, _ = load_segmentation_target(str(image), (h, w), names, project, (x0, y0, x1, y1))
        if target is not None:
            local = target[top:bottom, left:right]
            painted = segmentation_preview(np.where(local == 255, 0, local), region, len(names), class_names=names)[0]
            save("정답", painted, "무시 영역은 원본으로 표시")
        if labels is not None:
            mask = labels[y0+top:y0+bottom, x0+left:x0+right]
            painted = segmentation_preview(mask, region, len(names), class_names=names)[0]
            save("예측", painted, "최종 병합 마스크 · 면적 및 점수 필터 적용 전")
            for i, name in enumerate(names[1:], start=1):
                truth = "없음" if target is None else str(int((local == i).sum()))
                diagnostic.append(f"{name} 정답 {truth} / 예측 {int((mask == i).sum())} px")
    with Image.open(previews[0]["path"]) as original:
        display_size = original.size
    for name, (activation, shape, skip) in saved.items():
        if not np.isfinite(activation).all():
            continue
        if any(pad) and input_shape:
            activation = activation[:max(1, round(192*(1-pad[1]/input_shape[0]))),
                                    :max(1, round(192*(1-pad[0]/input_shape[1])))]
        heat = cv2.normalize(activation, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        rgb = cv2.applyColorMap(heat, cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
        rgb = cv2.resize(rgb, display_size, interpolation=cv2.INTER_LINEAR)
        save(name, rgb, f"{' × '.join(map(str, shape))} · 공간 외 토큰 {skip} · 평균 절댓값 {activation.mean():.4g}")
    bank = getattr(getattr(engine, "_patchcore_model", None), "memory_bank", None)
    if isinstance(bank, torch.Tensor):
        diagnostic.append(f"정상 특징 {bank.shape[0]}개, {bank.numel()*bank.element_size()/1048576:.2f} MiB")
    for key in ("raw_score", "threshold", "num_detections", "score", "defect_count"):
        val = (prediction.details or {}).get(key)
        if isinstance(val, (float, int)):
            diagnostic.append(f"{key} {val:.5g}")
    if not saved:
        diagnostic.append("이 실행 경로에서 좌표를 확인할 수 있는 중간 공간 특징이 없습니다.")
    if project.task != "segment" and getattr(engine, "_current_preview_rgb", None) is not None:
        save("최종 판정 · 전체", engine._current_preview_rgb, str(prediction.summary))
    return {"status": "completed", "output": {
        "previews": previews, "tiles": count, "index": tile_index, "input_shape": list(input_shape),
        "diagnostic": " · ".join(diagnostic), "image_hash": identity,
        "location": f"패치 {tile_index+1}/{count} · 축소 영역 기준 시작 {location} · 입력 우측/하단 패딩 {pad}",
        "elapsed": perf_counter()-start}}
