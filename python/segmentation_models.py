"""Compatibility entry point for `models.segmentation_models`."""
import sys
from models import segmentation_models as _implementation

sys.modules[__name__] = _implementation
