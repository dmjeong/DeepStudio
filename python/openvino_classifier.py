"""Compatibility entry point for `runtime.openvino_classifier`."""
import sys
from runtime import openvino_classifier as _implementation

sys.modules[__name__] = _implementation
