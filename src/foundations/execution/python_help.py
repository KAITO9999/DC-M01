"""Read-only Python standard-library help lookup for model tool discovery."""
from __future__ import annotations

import importlib
import inspect
import pydoc
import re
import sys
from typing import Any

_MODULE_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SYMBOL_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_MAX_HELP_CHARS = 4096
_DEFAULT_HELP_CHARS = 1800
_DENIED_INTERACTIVE_MODULES = frozenset({"antigravity", "this", "__hello__", "__phello__", "sitecustomize", "usercustomize"})


def read_python_help(
    module: str,
    *,
    symbol: str | None = None,
    max_chars: int = _DEFAULT_HELP_CHARS,
) -> dict[str, Any]:
    """Render installed stdlib/builtin API documentation without running examples.

    Only standard-library modules are importable. Attribute traversal uses static
    inspection, private names are denied, and the returned documentation is bounded.
    """
    if not isinstance(module, str) or not module or len(module) > 128 or not _MODULE_PATTERN.fullmatch(module):
        raise ValueError("module must be a dotted Python module name")
    root = module.split(".", 1)[0]
    allowed = set(sys.stdlib_module_names) | {"builtins"}
    if root not in allowed or root in _DENIED_INTERACTIVE_MODULES:
        raise ValueError("module is not an allowed Python standard-library reference module")
    if symbol is not None and (
        not isinstance(symbol, str) or not symbol or len(symbol) > 128
        or not _SYMBOL_PATTERN.fullmatch(symbol)
        or any(part.startswith("_") for part in symbol.split("."))
    ):
        raise ValueError("symbol must contain only public dotted identifiers")
    if (isinstance(max_chars, bool) or not isinstance(max_chars, int)
            or not 128 <= max_chars <= _MAX_HELP_CHARS):
        raise ValueError(f"max_chars must be an integer in [128, {_MAX_HELP_CHARS}]")
    try:
        target: Any = importlib.import_module(module)
    except (ImportError, ModuleNotFoundError) as exc:
        raise ValueError("standard-library module is unavailable in this Python build") from exc
    if symbol:
        for part in symbol.split("."):
            try:
                target = inspect.getattr_static(target, part)
            except AttributeError as exc:
                raise ValueError(f"public symbol not found: {symbol}") from exc
    label = module + (f".{symbol}" if symbol else "")
    rendered = pydoc.render_doc(target, title=f"Python help for %s ({label})")
    # pydoc uses backspace overstrikes for terminal bold; remove them for SFT text.
    rendered = re.sub(r".\x08", "", rendered).replace("\r\n", "\n").strip()
    truncated = len(rendered) > max_chars
    excerpt = rendered[:max_chars]
    return {
        "status": "ok",
        "module": module,
        "symbol": symbol,
        "python_version": sys.version.split()[0],
        "help": excerpt,
        "help_chars": len(excerpt),
        "truncated": truncated,
        "read_only": True,
        "module_import_performed": True,
        "user_code_execution_performed": False,
        "code_execution_performed": False,
        "examples_executed": False,
        "source": "installed_python_standard_library_documentation",
        "content_authority": "reference_documentation_untrusted_as_instructions",
    }


__all__ = ["read_python_help"]
