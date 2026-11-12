"""Compatibility alias for src.foundations.compute.executor."""
import sys as _sys
from importlib import import_module as _import_module

_implementation = _import_module("src.foundations.compute.executor")
_sys.modules[__name__] = _implementation
