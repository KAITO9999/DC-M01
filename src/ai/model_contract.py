"""Model-neutral DC-M integration contract and truthful capability declarations.

This contract describes what the DC-M host can do around a model without
pretending model-specific weights, recurrent states, or training are interchangeable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ModelIntegrationContract:
    provider_id: str
    model_family: str
    memory_route: str
    state_ownership: str
    training_route: str
    inference_backends: tuple[str, ...]
    capabilities: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("provider_id", "model_family", "memory_route", "state_ownership", "training_route"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not self.inference_backends or any(not item.strip() for item in self.inference_backends):
            raise ValueError("inference_backends must contain non-empty names")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("capabilities must be unique")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["inference_backends"] = list(self.inference_backends)
        result["capabilities"] = list(self.capabilities)
        return result


# Shared host capabilities that do not imply shared model internals.
DCM_SHARED_HOST_CAPABILITIES = (
    "dc_m_policy",
    "dc_m_logical_memory",
    "dc_m_persisted_interaction_history",
    "dc_m_verified_tool_context",
    "dc_m_answer_commit",
)


def compare_model_routes(
    native: ModelIntegrationContract, external: ModelIntegrationContract,
) -> dict[str, Any]:
    """Report common host route vs model-specific gaps without implying parity."""
    native_caps, external_caps = set(native.capabilities), set(external.capabilities)
    return {
        "shared_host_capabilities": sorted(native_caps & external_caps),
        "native_only_capabilities": sorted(native_caps - external_caps),
        "external_only_capabilities": sorted(external_caps - native_caps),
        "same_training_route": native.training_route == external.training_route,
        "same_state_ownership": native.state_ownership == external.state_ownership,
        "same_inference_backends": set(native.inference_backends) == set(external.inference_backends),
        "parity_claim": False,
    }
