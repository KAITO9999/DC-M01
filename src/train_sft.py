"""Compatibility entry point for src.ai.native.train_sft."""
import sys as _sys
from importlib import import_module as _import_module
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))

_implementation = _import_module("src.ai.native.train_sft")

if __name__ == "__main__":
    _implementation.main()
else:
    _sys.modules[__name__] = _implementation
