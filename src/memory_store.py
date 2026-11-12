"""Compatibility alias for src.foundations.memory.store."""
import sys as _sys
from importlib import import_module as _import_module

_implementation = _import_module("src.foundations.memory.store")
_sys.modules[__name__] = _implementation
