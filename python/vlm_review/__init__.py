"""Compatibility imports and CLI paths for the original VLM package."""

from importlib import import_module
import sys


def _alias_module(old_name):
    name = old_name.rsplit(".", 1)[-1]
    prefix = __name__.removesuffix("vlm_review")
    sys.modules[old_name] = import_module(f"{prefix}vlm.{name}")
