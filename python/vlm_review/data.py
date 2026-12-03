"""Compatibility import for vlm.data."""
if __name__ != "__main__":
    from . import _alias_module

    _alias_module(__name__)
