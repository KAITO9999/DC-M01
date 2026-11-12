"""Explicit work and experimental conversion routes into TinyCharGRU."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.ai.native.teacher_data import TeacherDataset


@dataclass(frozen=True, slots=True)
class ConversionRoute:
    id: str
    track: str
    method: str
    state: str
    input: str
    output: str
    requirements: tuple[str, ...]
    limitations: tuple[str, ...]


ROUTES = (
    ConversionRoute(
        id="work-text-sft",
        track="work",
        method="teacher-generated text → provenance → review → character SFT",
        state="available",
        input="prompt/completion text pairs from approved external teachers or licensed datasets",
        output="TinyCharGRU character-token SFT rows",
        requirements=("TeacherDataset artifact must be approved", "source/provenance must be retained"),
        limitations=("No teacher logits or hidden states are transferred", "quality depends on validation and source coverage"),
    ),
    ConversionRoute(
        id="experiment-token-logit-char-projection",
        track="experiment",
        method="teacher token logits → decoded text spans → character-vocabulary probability projection",
        state="prototype-required",
        input="per-token teacher logits with tokenizer decode and token-to-character alignment",
        output="student character-distribution targets",
        requirements=("teacher logits must be exposed for every aligned position", "multi-character tokens need a stable span alignment", "probability mass outside student vocabulary must be measured"),
        limitations=("naive one-token/one-character matching is invalid", "normalization, byte-fallback and multi-byte tokens can change alignment"),
    ),
    ConversionRoute(
        id="experiment-output-embedding-projection",
        track="experiment",
        method="teacher output embedding → learned projection → TinyCharGRU latent space",
        state="experimental",
        input="final output embeddings, tokenizer and student hidden state",
        output="projected feature targets",
        requirements=("both feature vectors must be captured at matching sequence positions", "projection layer must be trained and evaluated independently"),
        limitations=("final embeddings are not layer-wise residual-stream states", "different architecture dimensions require an adapter"),
    ),
    ConversionRoute(
        id="experiment-layerwise-hidden-state",
        track="experiment",
        method="teacher per-layer hidden state → student feature alignment",
        state="blocked-public-api",
        input="post-block residual stream for every selected transformer layer",
        output="layer-aligned student representation targets",
        requirements=("custom llama.cpp fork or future public API", "layer/token extraction and memory-bounded streaming"),
        limitations=("current public runtime does not expose general per-layer post-block states", "must not be claimed implemented from KV save/restore"),
    ),
    ConversionRoute(
        id="external-opaque-kv-state",
        track="experiment",
        method="llama.cpp slot state save/restore",
        state="verified-external-state-only",
        input="llama-server slot prompt/KV state snapshot",
        output="same-model external inference continuation snapshot",
        requirements=("same GGUF SHA-256", "same llama.cpp version and context", "compatible slot/runtime conditions"),
        limitations=("not TinyCharGRU hidden state", "not transferable teacher features or weights"),
    ),
    ConversionRoute(
        id="experiment-gguf-quantization",
        track="experiment",
        method="quantize external GGUF",
        state="not-a-tinychargru-conversion",
        input="llama.cpp-compatible GGUF transformer",
        output="quantized GGUF transformer",
        requirements=("GGUF architecture supported by llama-quantize"),
        limitations=("does not convert transformer weights into TinyCharGRU GRU weights", "retained only as a teacher-runtime compression experiment"),
    ),
)


def list_routes() -> list[dict[str, Any]]:
    return [
        {**asdict(route), "requirements": list(route.requirements), "limitations": list(route.limitations)}
        for route in ROUTES
    ]


def work_training_pairs(dataset: TeacherDataset) -> dict[str, Any]:
    """Return only explicitly approved teacher text pairs for the native SFT trainer."""
    pairs = dataset.approved_training_pairs()
    return {
        "track": "work",
        "route": "work-text-sft",
        "count": len(pairs),
        "pairs": pairs,
        "automatic_approval": False,
    }
