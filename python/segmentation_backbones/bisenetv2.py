"""Compatibility with existing bisenetv2 checkpoints."""
import sys
from models.segmentation_backbones import bisenetv2 as _implementation

sys.modules[__name__] = _implementation
