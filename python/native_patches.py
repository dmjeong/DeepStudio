"""Compatibility entry point for `dataset.native_patches`."""
import sys
from dataset import native_patches as _implementation

sys.modules[__name__] = _implementation
