"""Compatibility entry point for `models.builtin_models`."""
import sys
from models import builtin_models as _implementation

sys.modules[__name__] = _implementation
