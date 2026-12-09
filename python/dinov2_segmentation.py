"""Compatibility entry point for `models.dinov2_segmentation`."""
import sys
from models import dinov2_segmentation as _implementation

sys.modules[__name__] = _implementation
