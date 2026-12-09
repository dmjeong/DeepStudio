"""Compatibility entry point for `runtime.onnx_classifier`."""
import sys
from runtime import onnx_classifier as _implementation

sys.modules[__name__] = _implementation
