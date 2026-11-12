"""Compatibility alias for src.foundations.memory.reasoning."""
import sys as _sys
from importlib import import_module as _import_module

_implementation = _import_module("src.foundations.memory.reasoning")
_sys.modules[__name__] = _implementation
