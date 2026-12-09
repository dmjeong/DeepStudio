"""Compatibility entry point for `models.eomt`."""
import sys
from models import eomt as _implementation

sys.modules[__name__] = _implementation
