"""Compatibility entry point for `models.sam2_native`."""
import sys
from models import sam2_native as _implementation

sys.modules[__name__] = _implementation
