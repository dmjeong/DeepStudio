"""Compatibility entry point for `models.dinov2`."""
import sys
from models import dinov2 as _implementation

sys.modules[__name__] = _implementation
