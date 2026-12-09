"""Compatibility entry point for `models.transformer_segmenters`."""
import sys
from models import transformer_segmenters as _implementation

sys.modules[__name__] = _implementation
