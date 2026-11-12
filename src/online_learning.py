"""Compatibility alias for src.ai.native.online_learning."""
import sys as _sys
from importlib import import_module as _import_module

_implementation = _import_module("src.ai.native.online_learning")
_sys.modules[__name__] = _implementation
