"""Compatibility entry point for `models.upstream_models`."""
import sys
from models import upstream_models as _implementation

sys.modules[__name__] = _implementation
