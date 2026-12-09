"""Compatibility entry point for `models.cracksegnet`."""
import sys
from models import cracksegnet as _implementation

sys.modules[__name__] = _implementation
