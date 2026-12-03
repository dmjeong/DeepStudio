"""Synthetic defect generation, reference-based synthesis and reviewed sample storage."""

from pathlib import Path
import sys

# Standalone scripts can put just python/ on PYTHONPATH. Project-backed stores
# also use the shared annotation and persistence modules from gui/ and webapp/.
if not getattr(sys, "frozen", False):
    _root = Path(__file__).resolve().parents[2]
    for _folder in (_root, _root / "gui"):
        if str(_folder) not in sys.path:
            sys.path.append(str(_folder))
