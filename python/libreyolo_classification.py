"""Compatibility entry point for `models.libreyolo_classification`."""
import sys
from models import libreyolo_classification as _implementation

sys.modules[__name__] = _implementation
