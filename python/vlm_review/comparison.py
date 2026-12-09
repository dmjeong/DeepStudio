"""Compatibility import for vlm.comparison."""
if __name__ != "__main__":
    from . import _alias_module

    _alias_module(__name__)
