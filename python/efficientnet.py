"""Compatibility entry point for `models.efficientnet`."""
import sys
from models import efficientnet as _implementation

sys.modules[__name__] = _implementation
