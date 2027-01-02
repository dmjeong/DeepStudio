"""RF-DETR Keypoint Preview adapter for one annotated rigid object per image."""
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import tempfile

import torch
from torch import nn

from runtime.point_alignment import contract

WEIGHTS = "rf-detr-keypoint-preview-xlarge.pth"
SHA256 = "2b70ddf51d2b9e026b340030c7d9bd2cdca2532d081ec16fce8d1695b0ce6d98"
RELEASE = "1.14.3"


def verified_weights(path="", *, cancelled=lambda: False):
    from models.builtin_assets import user_asset_root, file_sha256
    if path:
        target = Path(path)
        if target.is_dir():
            target /= WEIGHTS
    else:
        target = user_asset_root() / "rfdetr" / WEIGHTS
        if not target.exists():
            import requests
            target.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                partial = Path(tmp) / WEIGHTS
                digest = sha256()
                url = "https://repo.roboflow.com/rfdetr/" + WEIGHTS
                try:
                    with requests.get(url, stream=True, timeout=(12, 60)) as response:
                        response.raise_for_status()
                        with partial.open("wb") as stream:
                            for block in response.iter_content(1024 * 1024):
                                if cancelled():
                                    raise InterruptedError()
                                stream.write(block)
                                digest.update(block)
                except requests.RequestException as e:
                    raise ValueError(f"공식 가중치를 받을 수 없습니다. {url} 파일을 받아 직접 선택하세요. {e}") from e
                if digest.hexdigest() != SHA256:
                    raise ValueError("다운로드한 RF-DETR 가중치의 SHA-256이 다릅니다.")
                partial.replace(target)
    if not target.is_file() or file_sha256(target) != SHA256:
        raise ValueError(f"공식 {WEIGHTS} 파일을 확인하세요. 파일이 없거나 SHA-256이 다릅니다.")
    return str(target.resolve())


def build(config, *, training=False, weights=None, device="cpu"):
    reference = contract(config)
    try:
        from rfdetr.config import RFDETRKeypointPreviewConfig, KeypointTrainConfig
        from rfdetr.models.lwdetr import build_model_from_config, build_criterion_from_config
        from rfdetr.models.weights import load_pretrain_weights
    except ImportError as exc:
        raise RuntimeError(f"정렬 학습 환경이 필요합니다. 전용 Python에서 pip install rfdetr=={RELEASE} "
                           f"einops 실행 후 다시 시도하세요. {exc}") from exc
    if version("rfdetr") != RELEASE:
        raise ValueError(f"정렬 모델은 rfdetr=={RELEASE} 버전을 사용하세요.")
    # A single matching group for one rigid object keeps VRAM down. Extra training
    # groups in the official person checkpoint are not used by this adapter.
    mc = RFDETRKeypointPreviewConfig(num_classes=1, num_keypoints_per_class=[len(reference)],
                                     group_detr=1, device=device, pretrain_weights=weights,
                                     resolution=config["input_size"])
    tc = KeypointTrainConfig(dataset_dir=".", output_dir=".")
    net = build_model_from_config(mc, tc)
    if weights:
        load_pretrain_weights(net, mc)
    if not training:
        return net
    criterion, _ = build_criterion_from_config(mc, tc)
    return net.to(device), criterion.to(device)


def predictions(logits, points):
    # Active slot 0, last class reserved. Channel 2 is findability in RF-DETR 1.14.3.
    rows = torch.cat((points[..., :2], points[..., 2:3].sigmoid()), dim=-1)
    return torch.cat((logits[..., :1].sigmoid(), rows.flatten(2)), dim=-1)


class Deployment(nn.Module):
    """Fixed RGB canvas, batch one. Leave query ranking and fitting in the host."""

    def __init__(self, net):
        super().__init__()
        self.net = net.eval()
        self.net.export()

    def forward(self, images):
        _, logits, points = self.net(images)
        return predictions(logits, points)


def load(path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(data, dict) or not isinstance(data.get("config"), dict):
        raise ValueError("정렬 학습으로 만든 best.pt를 선택하세요.")
    config = data["config"]
    net = build(config)
    net.load_state_dict(data["model"], strict=True)
    return net.eval(), config
