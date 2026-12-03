"""Compatibility entry point for `train.config`."""
import sys
from train import config as _implementation

sys.modules[__name__] = _implementation
