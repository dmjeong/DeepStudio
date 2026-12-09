"""Compatibility entry point for `models.patchcore`."""
import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("models.patchcore", run_name="__main__")
else:
    from models import patchcore as _implementation

    sys.modules[__name__] = _implementation
