"""Compatibility with existing stdcnet checkpoints."""
import sys
from models.segmentation_backbones import stdcnet as _implementation

sys.modules[__name__] = _implementation
