"""Compatibility entry point for `train.libreyolo_training`."""
import sys
from train import libreyolo_training as _implementation

sys.modules[__name__] = _implementation
