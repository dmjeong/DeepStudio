"""Compatibility entry point for `models.native_detection`."""
import sys
from models import native_detection as _implementation

sys.modules[__name__] = _implementation
