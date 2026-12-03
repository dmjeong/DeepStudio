"""Resolve the former desktop generation module names used by external scripts."""

from importlib import import_module
import sys

from .paths import ensure_python_path


def alias_module(old_name):
    ensure_python_path()
    name = old_name.rsplit(".", 1)[-1]
    sys.modules[old_name] = import_module(f"gen.{name}")
