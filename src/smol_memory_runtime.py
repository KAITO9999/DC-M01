"""Compatibility alias for src.ai.external.memory_runtime."""
import sys as _sys
from importlib import import_module as _import_module

_implementation = _import_module("src.ai.external.memory_runtime")
_sys.modules[__name__] = _implementation
