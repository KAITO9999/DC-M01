"""Compatibility alias for src.foundations.memory.workspace."""
import sys as _sys
from importlib import import_module as _import_module

_implementation = _import_module("src.foundations.memory.workspace")
_sys.modules[__name__] = _implementation
