"""Compatibility entry point for `train.native_detection_training`."""
import sys
from train import native_detection_training as _implementation

sys.modules[__name__] = _implementation
