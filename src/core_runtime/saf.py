"""Strict adapter to the system SAF; deliberately has no local-model fallback."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from src.core_runtime.providers import ProviderRegistry


class SAFUnavailableError(RuntimeError):
    pass


class SAFSelectionError(RuntimeError):
    pass


class SAFProviderSelector:
    def __init__(self, resolver: Callable[[dict[str, Any]], Mapping[str, Any]] | None, registry: ProviderRegistry) -> None:
        self._resolver = resolver
        self._registry = registry

    def select(self, *, task: str, capability: str) -> dict[str, Any]:
        if self._resolver is None:
            raise SAFUnavailableError(
                "System SAF resolver is not connected. Provider selection is blocked; no fallback is permitted."
            )
        if not isinstance(task, str) or not task.strip() or len(task) > 8192:
            raise ValueError("task must be a non-empty string <=8192 characters")
        if not isinstance(capability, str) or not capability.strip() or len(capability) > 128:
            raise ValueError("capability must be a non-empty string <=128 characters")
        try:
            response = self._resolver({
                "system": "SAF",
                "task": task,
                "required_capability": capability,
            })
        except Exception as exc:
            raise SAFSelectionError(f"SAF selection request failed: {type(exc).__name__}: {exc}") from exc
        if not isinstance(response, Mapping):
            raise SAFSelectionError("SAF response must be a mapping")
        provider_id = response.get("provider_id")
        if not isinstance(provider_id, str) or not provider_id:
            raise SAFSelectionError("SAF response did not identify a provider_id")
        try:
            provider = self._registry.resolve(provider_id, capability)
        except (KeyError, RuntimeError) as exc:
            raise SAFSelectionError(f"SAF selected an unavailable or untrusted Provider: {exc}") from exc
        return {
            "selection_system": "SAF",
            "provider_id": provider.id,
            "capability": capability,
            "selection_reason": str(response.get("reason", ""))[:1000],
            "provider": provider.to_dict(),
        }
