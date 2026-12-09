"""Compatibility entry point for `models.prepare_builtin_assets`."""
import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("models.prepare_builtin_assets", run_name="__main__")
else:
    from models import prepare_builtin_assets as _implementation

    sys.modules[__name__] = _implementation
