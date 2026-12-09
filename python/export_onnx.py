"""Compatibility entry point for `export.export_onnx`."""
import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("export.export_onnx", run_name="__main__")
else:
    from export import export_onnx as _implementation

    sys.modules[__name__] = _implementation
