"""Experiments package bootstrap."""

import os
import sys

# On Windows, NumPy/PyTorch may each ship Intel OpenMP (libiomp5md.dll),
# leading to the "OMP: Error #15" duplicate runtime crash. Force the
# permissive flag early so all experiment entrypoints inherit it.
if os.name == "nt":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_PATH = os.path.join(_PROJECT_ROOT, "src")

if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)
