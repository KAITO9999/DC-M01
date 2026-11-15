"""Vulkan compute backend for DC-M01 TinyCharGRU.

The canonical path exports an immutable snapshot from the live CPU-RAM model;
the on-disk Vulkan binary is a revisioned derived cache, never the source of truth.
"""
from __future__ import annotations

import json
import struct
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from src.ai.native.model import CharTokenizer, TinyCharGRU
from src.foundations.integrity import sha256_file
from src.weight_delta import WeightDeltaStore

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "dc_m01_tiny.pt"
EXECUTABLE = ROOT / "build" / "vulkan_gru_infer"
SHADER = ROOT / "build" / "gru_infer.spv"
WEIGHTS = ROOT / "build" / "dc_m01_weights.bin"
WEIGHT_MANIFEST = ROOT / "build" / "dc_m01_weights.manifest.json"
MAGIC = 0x44434D31
WEIGHT_NAMES = ["embedding.weight", "gru.weight_ih_l0", "gru.weight_hh_l0",
                "gru.bias_ih_l0", "gru.bias_hh_l0", "output.weight", "output.bias"]


def _load_model():
    if not CHECKPOINT.is_file(): raise FileNotFoundError(f"Missing checkpoint: {CHECKPOINT}")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, tokenizer, model


def _inferred_config(state: Mapping[str, torch.Tensor]) -> dict[str, int]:
    embedding = state["embedding.weight"]
    recurrent = state["gru.weight_hh_l0"]
    return {"vocab_size": int(embedding.shape[0]), "embedding_dim": int(embedding.shape[1]),
            "hidden_dim": int(recurrent.shape[1])}


def export_weights(state_dict: Mapping[str, torch.Tensor] | None = None,
                   model_config: Mapping[str, int] | None = None, *,
                   source_fingerprint: str | None = None, source_revision: int | None = None,
                   weights_path: str | Path = WEIGHTS,
                   manifest_path: str | Path = WEIGHT_MANIFEST) -> tuple[int, int, int]:
    """Serialize either checkpoint weights or a supplied canonical RAM snapshot."""
    source = "canonical_cpu_ram"
    if state_dict is None:
        checkpoint, _, _ = _load_model()
        state_dict = checkpoint["model_state_dict"]
        model_config = checkpoint["model_config"]
        source = "checkpoint_bootstrap"
    if model_config is None:
        model_config = _inferred_config(state_dict)
    config = {key: int(model_config[key]) for key in ("vocab_size", "embedding_dim", "hidden_dim")}
    fingerprint = source_fingerprint or WeightDeltaStore.fingerprint(state_dict)
    weights_path, manifest_path = Path(weights_path), Path(manifest_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    with weights_path.open("wb") as stream:
        stream.write(struct.pack("<4I", MAGIC, config["vocab_size"], config["embedding_dim"], config["hidden_dim"]))
        for name in WEIGHT_NAMES:
            if name not in state_dict: raise ValueError(f"canonical state is missing required tensor {name!r}")
            tensor = state_dict[name].detach().to(device="cpu", dtype=torch.float32).contiguous()
            stream.write(tensor.numpy().astype("<f4", copy=False).tobytes())
    manifest = {"schema_version": 1, "source": source, "model_config": config,
                "source_fingerprint": fingerprint, "source_revision": source_revision,
                "weight_bytes": weights_path.stat().st_size, "weight_file": weights_path.name,
                "weight_file_sha256": sha256_file(weights_path)}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return config["vocab_size"], config["embedding_dim"], config["hidden_dim"]



def _ensure_vulkan_compatible(model_config: Mapping[str, Any]) -> None:
    if bool(model_config.get("attention_io_mode", False)):
        raise RuntimeError(
            "Vulkan GRU backend does not implement attention_io_mode; use the CPU inference route."
        )

def _ensure_kernel() -> None:
    if not EXECUTABLE.is_file() or not SHADER.is_file():
        raise RuntimeError("Vulkan GRU kernel is not built; run scripts/build_vulkan_backend.sh")


def sync_weights_from_canonical(canonical_store: Any, *,
                                weights_path: str | Path = WEIGHTS,
                                manifest_path: str | Path = WEIGHT_MANIFEST) -> dict[str, Any]:
    """Refresh the Vulkan derived buffer only when the canonical fingerprint changes."""
    snapshot = canonical_store.snapshot()
    weights_path, manifest_path = Path(weights_path), Path(manifest_path)
    current_manifest = None
    if manifest_path.is_file() and weights_path.is_file():
        try: current_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError): current_manifest = None
    matches = (isinstance(current_manifest, dict)
               and current_manifest.get("schema_version") == 1
               and current_manifest.get("source_fingerprint") == snapshot.fingerprint
               and current_manifest.get("weight_bytes") == weights_path.stat().st_size
               and current_manifest.get("weight_file_sha256") == sha256_file(weights_path))
    if not matches:
        export_weights(snapshot.state_dict, snapshot.model_config,
                       source_fingerprint=snapshot.fingerprint, source_revision=snapshot.revision,
                       weights_path=weights_path, manifest_path=manifest_path)
    return {"updated": not matches, "model_id": snapshot.model_id,
            "canonical_revision": snapshot.revision, "canonical_fingerprint": snapshot.fingerprint,
            "weight_bytes": weights_path.stat().st_size, "manifest_path": str(manifest_path)}


def _ensure_ready() -> None:
    _ensure_kernel()
    valid = False
    if WEIGHTS.is_file() and WEIGHT_MANIFEST.is_file() and CHECKPOINT.is_file():
        try:
            checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
            manifest = json.loads(WEIGHT_MANIFEST.read_text(encoding="utf-8"))
            expected_fingerprint = WeightDeltaStore.fingerprint(checkpoint["model_state_dict"])
            valid = (isinstance(manifest, dict)
                     and manifest.get("schema_version") == 1
                     and manifest.get("source_fingerprint") == expected_fingerprint
                     and manifest.get("weight_bytes") == WEIGHTS.stat().st_size
                     and manifest.get("weight_file_sha256") == sha256_file(WEIGHTS))
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            valid = False
    if not valid:
        export_weights()


def generate(prompt: str, max_new_tokens: int = 24, *, canonical_store: Any | None = None,
             tokenizer: CharTokenizer | None = None) -> tuple[str, dict[str, str]]:
    if canonical_store is None:
        checkpoint, loaded_tokenizer, _ = _load_model()
        _ensure_vulkan_compatible(checkpoint.get("model_config", {}))
        _ensure_ready()
        if tokenizer is None:
            tokenizer = loaded_tokenizer
        source_details = {"weight_source": "checkpoint_bootstrap"}
    else:
        snapshot = canonical_store.snapshot()
        _ensure_vulkan_compatible(snapshot.model_config)
        _ensure_kernel()
        source_details = sync_weights_from_canonical(canonical_store)
        if tokenizer is None:
            _, tokenizer, _ = _load_model()
    token_ids = tokenizer.encode(prompt) + [2]
    command = [str(EXECUTABLE), str(WEIGHTS), str(SHADER),
               ",".join(str(x) for x in token_ids), str(max(1, min(max_new_tokens, 128)))]
    result = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
    if result.returncode != 0 or "status=OK" not in result.stdout:
        raise RuntimeError((result.stderr or result.stdout or "Vulkan inference failed").strip())
    fields = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1); fields[key] = value
    generated = [int(value) for value in fields.get("ids", "").split(",") if value]
    return tokenizer.decode(generated), {"device": fields.get("device", "unknown"),
        "status": fields.get("status", "ERROR"), **{key: str(value) for key, value in source_details.items()}}


def probe_inference(*, repeats: int = 3, minimum_speedup: float = 0.15) -> tuple[bool, str]:
    """Require output parity and a measured end-to-end win before enabling Vulkan inference."""
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 3:
        raise ValueError("repeats must be at least three")
    if isinstance(minimum_speedup, bool) or not isinstance(minimum_speedup, (int, float)) or not 0 <= minimum_speedup < 1:
        raise ValueError("minimum_speedup must be in [0, 1)")
    try:
        _, tokenizer, model = _load_model()
        _ensure_vulkan_compatible(model_config={
            "attention_io_mode": bool(model.attention_io_mode),
        })
        prompt = "数値 7 に対して応答せよ。"
        token_budget = 32
        from src.canonical_weights import CanonicalWeightStore
        canonical = CanonicalWeightStore(model)
        # Warm both paths once, then measure complete per-request execution. The
        # Vulkan timing intentionally includes weight sync/process/device overhead.
        warm_gpu, details = generate(
            prompt, max_new_tokens=token_budget, canonical_store=canonical, tokenizer=tokenizer,
        )
        warm_cpu = model.generate(prompt, tokenizer, max_new_tokens=token_budget)
        if warm_gpu != warm_cpu:
            return False, f"vulkan_output_mismatch:{details.get('device', 'unknown')}"
        gpu_times: list[float] = []
        cpu_times: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter()
            gpu_answer, details = generate(
                prompt, max_new_tokens=token_budget, canonical_store=canonical, tokenizer=tokenizer,
            )
            gpu_times.append(time.perf_counter() - started)
            started = time.perf_counter()
            cpu_answer = model.generate(prompt, tokenizer, max_new_tokens=token_budget)
            cpu_times.append(time.perf_counter() - started)
            if gpu_answer != cpu_answer:
                return False, f"vulkan_output_mismatch:{details.get('device', 'unknown')}"
        gpu_median = sorted(gpu_times)[len(gpu_times) // 2]
        cpu_median = sorted(cpu_times)[len(cpu_times) // 2]
        speedup = (cpu_median - gpu_median) / max(cpu_median, 1e-12)
        if speedup < minimum_speedup:
            return False, (
                f"vulkan_not_faster_end_to_end:device={details.get('device', 'unknown')};"
                f"gpu_median_ms={gpu_median * 1000:.3f};cpu_median_ms={cpu_median * 1000:.3f};"
                f"speedup={speedup:.3f};required={minimum_speedup:.3f}"
            )
        return True, (
            f"vulkan_gru_inference_ok:{details.get('device', 'unknown')};"
            f"gpu_median_ms={gpu_median * 1000:.3f};cpu_median_ms={cpu_median * 1000:.3f};"
            f"speedup={speedup:.3f}"
        )
    except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
        return False, f"vulkan_inference_unavailable:{type(exc).__name__}:{exc}"

if __name__ == "__main__":
    ok, detail = probe_inference()
    print(f"Vulkan_GPU={'OK' if ok else 'WARNING'}")
    print(detail)
