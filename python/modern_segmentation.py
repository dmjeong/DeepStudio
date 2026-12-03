"""Compatibility entry point for `models.modern_segmentation`."""
import sys
from models import modern_segmentation as _implementation

sys.modules[__name__] = _implementation
