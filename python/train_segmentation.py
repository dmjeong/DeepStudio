"""Compatibility entry point for `train.train_segmentation`."""
import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("train.train_segmentation", run_name="__main__")
else:
    from train import train_segmentation as _implementation

    sys.modules[__name__] = _implementation
