"""Compatibility entry point for `models.siglip2_classifier`."""
import sys
from models import siglip2_classifier as _implementation

sys.modules[__name__] = _implementation
