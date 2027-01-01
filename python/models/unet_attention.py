"""Optional U-Net bottleneck. Implements the split/attention design evaluated in Studio."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def _projection(inputs, outputs, *, spatial=False, activation=False):
    layers = [
        nn.Conv2d(inputs, outputs, 3 if spatial else 1, padding=int(spatial),
                  groups=inputs if spatial else 1, bias=False),
        nn.BatchNorm2d(outputs),
    ]
    if activation:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class UNetC2PSA(nn.Module):
    """Mix half the channels globally, preserving the other path and U-Net skips.

    Input/output are NCHW with the same shape. Only the query axis is split for
    larger maps. Keys and values still cover the full feature map for every query.
    """

    def __init__(self, channels):
        super().__init__()
        if channels not in (128, 512):
            raise ValueError("C2PSA는 U-Net Lite(128채널)와 ResNet18(512채널)에서 지원합니다.")
        d = channels // 2
        self.heads = d // 64
        self.enter = _projection(channels, channels, activation=True)
        self.exit = _projection(channels, channels, activation=True)
        self.linear = _projection(d, 2 * d)
        self.local = _projection(d, d, spatial=True)
        self.out = _projection(d, d)
        self.ff = nn.Sequential(_projection(d, channels, activation=True), _projection(channels, d))

    @staticmethod
    def _attend(query, key, value):
        weights = torch.softmax((query.transpose(-1, -2) @ key) / (32 ** 0.5), dim=-1)
        return value @ weights.transpose(-1, -2)

    def forward(self, features):
        direct, branch = self.enter(features).chunk(2, dim=1)
        qkv = self.linear(branch).reshape(branch.size(0), self.heads, 128, -1)
        query, key, value = qkv.split((32, 32, 64), dim=2)
        # ONNX spatial dimensions are fixed. Keep the batch axis symbolic.
        if query.size(-1) <= 1024:
            context = self._attend(query, key, value)
        else:
            # Recompute the softmax in backward instead of saving every N x N matrix.
            parts = []
            for part in query.split(512, dim=-1):
                if self.training and torch.is_grad_enabled():
                    parts.append(checkpoint(self._attend, part, key, value, use_reentrant=False))
                else:
                    parts.append(self._attend(part, key, value))
            context = torch.cat(parts, dim=-1)
        mixed = branch + self.out(context.reshape_as(branch) + self.local(value.reshape_as(branch)))
        return self.exit(torch.cat((direct, mixed + self.ff(mixed)), dim=1))
