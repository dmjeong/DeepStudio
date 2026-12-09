"""Compatibility with existing stdc_model checkpoints."""
import sys
from models.segmentation_backbones import stdc_model as _implementation

sys.modules[__name__] = _implementation
