"""Compatibility launcher for vlm.setup_runtime."""
if __name__ == "__main__":
    from pathlib import Path
    from runpy import run_path

    run_path(str(Path(__file__).resolve().parents[1] / "vlm" / "setup_runtime.py"), run_name="__main__")
else:
    from . import _alias_module

    _alias_module(__name__)
