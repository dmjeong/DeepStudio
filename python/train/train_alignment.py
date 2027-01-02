"""One ROI per file, ordered landmark supervision and validation in source pixels."""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from models.builtin_assets import file_sha256
from models.rf_keypoints import build, predictions, verified_weights, RELEASE
from runtime.point_alignment import FORMAT, check_points, contract, decode, input_tensor, read_image


def examples(manifest, splits, *, config=None):
    path = Path(manifest)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    count = data["count"]
    if data.get("version") != 1 or type(count) is not int or not 3 <= count <= 12:
        raise ValueError("정렬 작업 파일의 버전과 기준점 수를 확인하세요.")
    seen, result = {}, {s: [] for s in splits}
    reference, shape = None, None
    if config is not None:
        if count != len(contract(config)):
            raise ValueError("기준점 개수가 시험 모델과 다릅니다.")
        shape = (config["height"], config["width"])
    for item in data["items"]:
        split = item["split"]
        if split not in ("train", "val", "test"):
            raise ValueError("데이터 구분은 train, val, test 중 하나여야 합니다.")
        if split not in splits:
            continue
        source = (path.parent / item["file"]).resolve()
        if not source.is_file():
            raise ValueError(f"원본 영상이 없습니다. {source}")
        digest = file_sha256(source)
        if digest in seen:
            raise ValueError(f"중복 영상입니다. {seen[digest]} / {source}")
        seen[digest] = source.name
        h, w = read_image(source).shape[:2]
        if shape and shape != (h, w):
            raise ValueError(f"정렬 영상 크기를 {shape[1]}×{shape[0]}에 맞추세요. {source.name}")
        shape = (h, w)
        try:
            points = check_points(item["points"], w, h, count)
        except ValueError as e:
            raise ValueError(f"{source.name} · {e}") from e
        if split == "train" and item["file"] == data["reference"]:
            reference = points.tolist()
        result[split].append((source, points, digest))
    for split, rows in result.items():
        if not rows:
            raise ValueError(f"{split} 영상과 기준점 정답이 필요합니다.")
    if "train" in result and reference is None:
        raise ValueError("Train 영상 하나를 기준 영상으로 지정하세요.")
    return result, reference, shape


def annotation_id(rows, reference):
    # Hash the reference, split boundaries, order and positions, never local paths.
    payload = [reference, [[(digest, points.tolist()) for _, points, digest in rows[split]]
                          for split in ("train", "val")]]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _sample(row, cfg):
    src, points, _ = row
    rgb = input_tensor(read_image(src), cfg["input_size"])
    xy = points / [cfg["width"], cfg["height"]]
    lo, hi = xy.min(0), xy.max(0)
    # The detector's training box is the extent of the visible landmarks.
    box = np.r_[(lo + hi) * .5, hi - lo]
    return torch.from_numpy(rgb), {
        "boxes": torch.tensor(box[None], dtype=torch.float32),
        "labels": torch.zeros(1, dtype=torch.int64),
        "keypoints": torch.tensor(np.c_[xy, np.full(len(xy), 2)][None], dtype=torch.float32)
    }


def _batches(rows, cfg, n, device):
    for start in range(0, len(rows), n):
        samples = [_sample(r, cfg) for r in rows[start:start+n]]
        batch = torch.stack([x for x, _ in samples]).to(device)
        targets = [{k: v.to(device) for k, v in labels.items()} for _, labels in samples]
        yield batch, targets


def _validation(net, rows, cfg, device, check):
    errors, held = [], 0
    net.eval()
    with torch.no_grad():
        for row in rows:
            check()
            x, _ = _sample(row, cfg)
            raw = net(x.unsqueeze(0).to(device))
            out = predictions(raw["pred_logits"], raw["pred_keypoints"])
            decoded = decode(out.cpu().numpy(), cfg)
            held += decoded["pose"] is None
            errors.extend(np.linalg.norm(np.asarray(decoded["points"])[:, :2] - row[1], axis=1))
    # Score all points, including rejected objects, so reducing coverage cannot improve Best.
    return float(np.mean(errors)), held


def train(payload, folder, check, log):
    rows, reference, (h, w) = examples(payload["manifest"], ("train", "val"))
    epochs, batch = payload["epochs"], payload["batch"]
    lr = float(payload["lr"])
    if (type(epochs) is not int or not 1 <= epochs <= 2000 or type(batch) is not int or
            not 1 <= batch <= 64 or not 0 < lr <= .1):
        raise ValueError("에폭 1~2000, 배치 1~64, 학습률 0 초과 0.1 이하로 설정하세요.")
    cfg = dict(format=FORMAT, task="keypoint", width=w, height=h, reference=reference,
               input_size=payload["size"], score=payload["score"], tolerance=payload["tolerance"],
               rfdetr=RELEASE, architecture="rf-detr-keypoint-preview")
    contract(cfg)
    device = payload["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cuda", "cpu") or device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA를 사용할 수 없습니다. GPU 환경을 준비하거나 CPU를 선택하세요.")
    log(f"정렬 학습 · {device} · {w}×{h} → {cfg['input_size']} · 기준점 {len(reference)}개")
    weights = None
    if payload["pretrained"]:
        log("RF-DETR 공식 사전학습 가중치 확인")
        weights = verified_weights(payload.get("weights"), cancelled=check)
    check()
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    net, criterion = build(cfg, training=True, weights=weights, device=device)
    freeze = bool(payload.get("freeze", False))
    if freeze and weights is None:
        raise ValueError("처음부터 학습할 때는 백본 고정을 해제하세요.")
    if freeze:
        net.backbone.requires_grad_(False)
    head, encoder = [], []
    for name, parameter in net.named_parameters():
        if parameter.requires_grad:
            (encoder if name.startswith("backbone.") else head).append(parameter)
    optimizer = torch.optim.AdamW([{"params": head, "lr": lr}, {"params": encoder, "lr": lr * .1}],
                                  weight_decay=1e-4)
    best, history = float("inf"), []
    checkpoint = folder / "best.pt"
    cfg["annotation_id"] = annotation_id(rows, reference)
    cfg["training_hashes"] = [digest for group in rows.values() for _, _, digest in group]
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        net.train()
        if freeze:
            net.backbone.eval()
        losses = []
        rng.shuffle(rows["train"])
        for x, targets in _batches(rows["train"], cfg, batch, device):
            check()
            optimizer.zero_grad(set_to_none=True)
            terms = criterion(net(x), targets)
            loss = sum(terms[k] * scale for k, scale in criterion.weight_dict.items() if k in terms)
            if not torch.isfinite(loss):
                raise ValueError("정렬 손실이 유한하지 않습니다. 학습률과 기준점을 확인하세요.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        error, held = _validation(net, rows["val"], cfg, device, check)
        if not math.isfinite(error):
            raise ValueError("검증 오류가 유한하지 않습니다.")
        if error < best:
            best = error
            best_epoch = epoch
            temp = checkpoint.with_suffix(".tmp")
            torch.save({"model": net.state_dict(), "config": cfg, "epoch": epoch, "val_px": best}, temp)
            temp.replace(checkpoint)
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_px=error,
                            held=held, seconds=time.monotonic() - start))
        log(f"{epoch}/{epochs} · Loss {history[-1]['loss']:.4f} · 검증 {error:.2f} px · "
            f"보류 {held}/{len(rows['val'])} · Best {best_epoch} · {history[-1]['seconds']:.1f}초")
    settings = {k: payload[k] for k in ("lr", "batch", "epochs", "pretrained", "freeze") if k in payload}
    report = dict(history=history, device=device, seed=17, settings=settings, config=cfg,
                  best_epoch=best_epoch, best_px=best)
    (folder / "training.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(model=str(checkpoint), message=f"Best {best_epoch} 에폭 · 검증 기준점 평균 오차 {best:.2f} px")
