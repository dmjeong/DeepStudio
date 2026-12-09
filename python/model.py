"""Compatibility entry point for `models.model`."""
import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("models.model", run_name="__main__")
else:
    from models import model as _implementation

    sys.modules[__name__] = _implementation
