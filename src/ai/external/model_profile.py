"""Validated, immutable model identity and DC-M01 execution profile."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from src.foundations.integrity import sha256_file

_FORBIDDEN_METADATA_ROUTES = (
    "history_eligible",
    "moe_routing_eligible",
    "adaptive_transform_eligible",
    "weight_mutation_eligible",
)


def load_model_profile(
    path: str | Path,
    *,
    model_path_override: str | Path | None = None,
) -> dict[str, Any]:
    """Load a model profile, verify the immutable weights, and validate policy."""
    profile_path = Path(path).expanduser().resolve()
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"model profile could not be loaded: {profile_path}") from exc
    if not isinstance(profile, dict) or profile.get("schema_version") != 1:
        raise ValueError("model profile schema_version must be 1")

    model = profile.get("model")
    if not isinstance(model, dict):
        raise TypeError("model profile model must be an object")
    model_id = model.get("id")
    architecture = model.get("architecture")
    expected_sha = model.get("sha256")
    source_path = model_path_override or model.get("path")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model id must be a non-empty string")
    if not isinstance(architecture, str) or not architecture.strip():
        raise ValueError("model architecture must be a non-empty string")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError("model sha256 must contain 64 hexadecimal characters")
    try:
        int(expected_sha, 16)
    except ValueError as exc:
        raise ValueError("model sha256 must be hexadecimal") from exc
    if not isinstance(source_path, (str, Path)) or not str(source_path).strip():
        raise ValueError("model path must be configured")
    model_path_resolved = Path(source_path).expanduser().resolve()
    if not model_path_resolved.is_file():
        raise FileNotFoundError(f"model file not found: {model_path_resolved}")
    actual_sha = sha256_file(model_path_resolved)
    if actual_sha != expected_sha.lower():
        raise ValueError("model file SHA256 does not match the immutable model profile")

    master = model.get("master_checkpoint")
    verified_master: dict[str, Any] | None = None
    if master is not None:
        if not isinstance(master, dict):
            raise TypeError("model master_checkpoint must be an object")
        master_path = master.get("path")
        master_sha = master.get("sha256")
        if not isinstance(master_path, str) or not master_path.strip():
            raise ValueError("model master_checkpoint.path must be configured")
        if not isinstance(master_sha, str) or len(master_sha) != 64:
            raise ValueError("model master_checkpoint.sha256 must contain 64 hexadecimal characters")
        try:
            int(master_sha, 16)
        except ValueError as exc:
            raise ValueError("model master_checkpoint.sha256 must be hexadecimal") from exc
        resolved_master_path = Path(master_path).expanduser().resolve()
        if not resolved_master_path.is_file():
            raise FileNotFoundError(f"master checkpoint not found: {resolved_master_path}")
        actual_master_sha = sha256_file(resolved_master_path)
        if actual_master_sha != master_sha.lower():
            raise ValueError("master checkpoint SHA256 does not match the immutable model profile")
        if master.get("precision") not in {"BF16", "FP16", "FP32"}:
            raise ValueError("master checkpoint precision must be BF16, FP16, or FP32")
        verified_master = copy.deepcopy(master)
        verified_master["path"] = str(resolved_master_path)
        verified_master["verified_sha256"] = actual_master_sha

    policy = model.get("metadata_policy")
    if not isinstance(policy, dict) or policy.get("immutable") is not True:
        raise ValueError("model metadata policy must declare immutable=true")
    invalid_routes = [key for key in _FORBIDDEN_METADATA_ROUTES if policy.get(key) is not False]
    if invalid_routes:
        raise ValueError(
            "model metadata policy must disable history/MoE/adaptive mutation routes: "
            + ", ".join(invalid_routes)
        )

    control = profile.get("control")
    if not isinstance(control, dict):
        raise TypeError("model profile control must be an object")
    system_prompt = control.get("system_prompt")
    reasoning = control.get("reasoning", "off")
    if not isinstance(system_prompt, str) or not system_prompt.strip() or len(system_prompt) > 8000:
        raise ValueError("control.system_prompt must be non-empty and at most 8000 characters")
    if reasoning not in {"off", "on", "auto"}:
        raise ValueError("control.reasoning must be off, on, or auto")

    generation = profile.get("generation", {})
    if not isinstance(generation, dict):
        raise TypeError("generation must be an object")
    generation = {
        "max_tokens": generation.get("max_tokens", 192),
        "temperature": generation.get("temperature", 0.7),
        "top_p": generation.get("top_p", 0.8),
        "top_k": generation.get("top_k", 20),
        "presence_penalty": generation.get("presence_penalty", 0.0),
        "seed": generation.get("seed", 11),
    }
    if isinstance(generation["max_tokens"], bool) or not isinstance(generation["max_tokens"], int) or not 32 <= generation["max_tokens"] <= 2048:
        raise ValueError("generation.max_tokens must be an integer in [32, 2048]")
    for key in ("temperature", "top_p", "presence_penalty"):
        value = generation[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"generation.{key} must be a finite number")
    if not 0.0 <= float(generation["temperature"]) <= 2.0:
        raise ValueError("generation.temperature must be in [0, 2]")
    if not 0.0 < float(generation["top_p"]) <= 1.0:
        raise ValueError("generation.top_p must be in (0, 1]")
    if not -2.0 <= float(generation["presence_penalty"]) <= 2.0:
        raise ValueError("generation.presence_penalty must be in [-2, 2]")
    top_k = generation["top_k"]
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= 200:
        raise ValueError("generation.top_k must be an integer in [0, 200]")
    seed = generation["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not -(2**31) <= seed < 2**31:
        raise ValueError("generation.seed must be a signed 32-bit integer")

    memory = profile.get("memory", {})
    if not isinstance(memory, dict):
        raise TypeError("memory must be an object")
    max_history = memory.get("max_history", 8)
    max_context_bytes = memory.get("max_context_bytes", 12000)
    tool_calls_enabled = memory.get("tool_calls_enabled", True)
    max_tool_calls = memory.get("max_tool_calls", 3)
    storage_cache_bytes = memory.get("storage_cache_bytes", 256 * 1024 * 1024)
    reasoning_executor = memory.get("reasoning_executor", "CPU")
    preallocation = memory.get("preallocation", {})
    if isinstance(max_history, bool) or not isinstance(max_history, int) or not 1 <= max_history <= 8:
        raise ValueError("memory.max_history must be an integer in [1, 8]")
    if isinstance(max_context_bytes, bool) or not isinstance(max_context_bytes, int) or not 1024 <= max_context_bytes <= 12000:
        raise ValueError("memory.max_context_bytes must be an integer in [1024, 12000]")
    if not isinstance(tool_calls_enabled, bool):
        raise TypeError("memory.tool_calls_enabled must be boolean")
    if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int) or not 1 <= max_tool_calls <= 4:
        raise ValueError("memory.max_tool_calls must be an integer in [1, 4]")
    if isinstance(storage_cache_bytes, bool) or not isinstance(storage_cache_bytes, int) or not 0 <= storage_cache_bytes <= 8 * 1024**3:
        raise ValueError("memory.storage_cache_bytes must be an integer in [0, 8 GiB]")
    if not isinstance(reasoning_executor, str) or reasoning_executor not in {"CPU", "RUST"}:
        raise ValueError("memory.reasoning_executor must be CPU or RUST; accelerator routing remains separately gated")
    if not isinstance(preallocation, dict):
        raise TypeError("memory.preallocation must be an object")
    preallocation_enabled = preallocation.get("enabled", False)
    if not isinstance(preallocation_enabled, bool):
        raise TypeError("memory.preallocation.enabled must be boolean")
    preallocation_scope = preallocation.get("scope", "external_model_process")
    if preallocation_scope not in {"same_process", "external_model_process"}:
        raise ValueError("memory.preallocation.scope is unsupported")
    preallocation_unit = preallocation.get("unit_bytes", 512 * 1024 * 1024)
    preallocation_reserve = preallocation.get("safety_reserve_bytes", 2 * 1024**3)
    preallocation_max = preallocation.get("max_bytes", 2 * 1024**3)
    preallocation_min = preallocation.get("minimum_bytes", 512 * 1024**2)
    preallocation_free_fraction = preallocation.get("free_fraction", 0.50)
    preallocation_reclaimable_fraction = preallocation.get("reclaimable_fraction", 0.10)
    for value, name, minimum in (
        (preallocation_unit, "unit_bytes", 1),
        (preallocation_reserve, "safety_reserve_bytes", 0),
        (preallocation_max, "max_bytes", 0),
        (preallocation_min, "minimum_bytes", 0),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum or value > 8 * 1024**3:
            raise ValueError(f"memory.preallocation.{name} must be an integer in its supported range")
    for value, name in ((preallocation_free_fraction, "free_fraction"),
                        (preallocation_reclaimable_fraction, "reclaimable_fraction")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < float(value) <= 1.0:
            raise ValueError(f"memory.preallocation.{name} must be within (0, 1]")
    memory_result = {
        "max_history": max_history,
        "max_context_bytes": max_context_bytes,
        "tool_calls_enabled": tool_calls_enabled,
        "max_tool_calls": max_tool_calls,
        "storage_cache_bytes": storage_cache_bytes,
        "reasoning_executor": reasoning_executor,
        "preallocation": {
            "enabled": preallocation_enabled,
            "scope": preallocation_scope,
            "unit_bytes": preallocation_unit,
            "safety_reserve_bytes": preallocation_reserve,
            "max_bytes": preallocation_max,
            "minimum_bytes": preallocation_min,
            "free_fraction": float(preallocation_free_fraction),
            "reclaimable_fraction": float(preallocation_reclaimable_fraction),
        },
    }

    runtime = profile.get("runtime", {})
    if not isinstance(runtime, dict):
        raise TypeError("runtime must be an object")
    context_size = runtime.get("context_size", 2048)
    parallel_slots = runtime.get("parallel_slots", 1)
    duplex = runtime.get("duplex", {})
    if isinstance(parallel_slots, bool) or not isinstance(parallel_slots, int) or not 1 <= parallel_slots <= 4:
        raise ValueError("runtime.parallel_slots must be an integer in [1, 4]")
    if not isinstance(duplex, dict):
        raise TypeError("runtime.duplex must be an object")
    duplex_enabled = duplex.get("enabled", False)
    duplex_max_pending = duplex.get("max_pending", 4)
    if not isinstance(duplex_enabled, bool):
        raise TypeError("runtime.duplex.enabled must be boolean")
    if isinstance(duplex_max_pending, bool) or not isinstance(duplex_max_pending, int) or not 1 <= duplex_max_pending <= 16:
        raise ValueError("runtime.duplex.max_pending must be an integer in [1, 16]")
    if duplex_enabled and parallel_slots < 2:
        raise ValueError("runtime.duplex.enabled requires at least two shared-model server slots")
    threads = runtime.get("threads", 2)
    request_timeout_seconds = runtime.get("request_timeout_seconds", 90)
    backend = runtime.get("backend", "CPU")
    load_mode = runtime.get("load_mode", "auto")
    if load_mode not in {"auto", "none", "mmap", "mlock", "mmap+mlock", "dio"}:
        raise ValueError("runtime.load_mode must be one of auto, none, mmap, mlock, mmap+mlock, or dio")
    speculative_type = runtime.get("speculative_type", "none")
    speculative_draft_max = runtime.get("speculative_draft_max", 3)
    if speculative_type not in {"none", "draft-mtp"}:
        raise ValueError("runtime.speculative_type must be none or draft-mtp")
    if (
        isinstance(speculative_draft_max, bool)
        or not isinstance(speculative_draft_max, int)
        or not 1 <= speculative_draft_max <= 16
    ):
        raise ValueError("runtime.speculative_draft_max must be an integer in [1, 16]")
    if speculative_type == "draft-mtp":
        architecture_facts = model.get("architecture_facts", {})
        if architecture != "qwen35" or not isinstance(architecture_facts, dict) or architecture_facts.get("source_has_mtp_head") is not True:
            raise ValueError("runtime.speculative_type draft-mtp requires a Qwen3.5 model with an MTP head")
    if isinstance(context_size, bool) or not isinstance(context_size, int) or not 512 <= context_size <= 32768:
        raise ValueError("runtime.context_size must be an integer in [512, 32768]")
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 16:
        raise ValueError("runtime.threads must be an integer in [1, 16]")
    if (
        isinstance(request_timeout_seconds, bool)
        or not isinstance(request_timeout_seconds, int)
        or not 5 <= request_timeout_seconds <= 180
    ):
        raise ValueError("runtime.request_timeout_seconds must be an integer in [5, 180]")
    if backend not in {"CPU", "GPU", "AUTO"}:
        raise ValueError("runtime.backend must be CPU, GPU, or AUTO; NPU requires a separate integrated executor")
    vision_enabled = runtime.get("vision_enabled", False)
    if not isinstance(vision_enabled, bool):
        raise TypeError("runtime.vision_enabled must be boolean")
    image_min_tokens = runtime.get("image_min_tokens")
    if image_min_tokens is not None:
        if (
            isinstance(image_min_tokens, bool)
            or not isinstance(image_min_tokens, int)
            or not 1 <= image_min_tokens <= 4096
        ):
            raise ValueError("runtime.image_min_tokens must be an integer in [1, 4096]")
        if not vision_enabled:
            raise ValueError("runtime.image_min_tokens requires vision_enabled=true")
    mmproj_path_value = runtime.get("mmproj_path")
    mmproj_sha_value = runtime.get("mmproj_sha256")
    verified_mmproj_path: str | None = None
    verified_mmproj_sha: str | None = None
    if mmproj_path_value is not None or mmproj_sha_value is not None or vision_enabled:
        if not isinstance(mmproj_path_value, str) or not mmproj_path_value.strip():
            raise ValueError("runtime.mmproj_path must be configured when vision is enabled")
        if not isinstance(mmproj_sha_value, str) or len(mmproj_sha_value) != 64:
            raise ValueError("runtime.mmproj_sha256 must contain 64 hexadecimal characters")
        try:
            int(mmproj_sha_value, 16)
        except ValueError as exc:
            raise ValueError("runtime.mmproj_sha256 must be hexadecimal") from exc
        resolved_mmproj_path = Path(mmproj_path_value).expanduser().resolve()
        if not resolved_mmproj_path.is_file():
            raise FileNotFoundError(f"multimodal projector not found: {resolved_mmproj_path}")
        actual_mmproj_sha = sha256_file(resolved_mmproj_path)
        if actual_mmproj_sha != mmproj_sha_value.lower():
            raise ValueError("multimodal projector SHA256 does not match the runtime profile")
        if not vision_enabled:
            raise ValueError("runtime.vision_enabled must be true when mmproj is configured")
        verified_mmproj_path = str(resolved_mmproj_path)
        verified_mmproj_sha = actual_mmproj_sha

    result = copy.deepcopy(profile)
    result["model"]["path"] = str(model_path_resolved)
    result["model"]["verified_sha256"] = actual_sha
    if verified_master is not None:
        result["model"]["master_checkpoint"] = verified_master
    result["generation"] = generation
    result["memory"] = memory_result
    result["runtime"] = {
        "context_size": context_size,
        "parallel_slots": parallel_slots,
        "duplex": {"enabled": duplex_enabled, "max_pending": duplex_max_pending},
        "threads": threads,
        "request_timeout_seconds": request_timeout_seconds,
        "backend": backend,
        "load_mode": load_mode,
        "speculative_type": speculative_type,
        "speculative_draft_max": speculative_draft_max,
        "vision_enabled": vision_enabled,
        "image_min_tokens": image_min_tokens,
        "mmproj_path": verified_mmproj_path,
        "mmproj_sha256": verified_mmproj_sha,
    }
    result["control"]["reasoning"] = reasoning
    result["profile_path"] = str(profile_path)
    return result