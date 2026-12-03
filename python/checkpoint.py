"""Compatibility entry point for `train.checkpoint`."""
import sys
from train import checkpoint as _implementation

sys.modules[__name__] = _implementation
