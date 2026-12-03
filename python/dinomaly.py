"""Compatibility entry point for `models.dinomaly`."""
import sys
from models import dinomaly as _implementation

sys.modules[__name__] = _implementation
