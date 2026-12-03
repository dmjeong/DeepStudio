"""Compatibility with existing sctnet checkpoints."""
import sys
from models.segmentation_backbones import sctnet as _implementation

sys.modules[__name__] = _implementation
