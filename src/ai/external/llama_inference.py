"""360M GGUF inference entry point with honest CPU/GPU/NPU route qualification."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from src.ai.external.llama_cpp import ExternalLLMRunner, ModelRuntimeError

DEFAULT_MODEL = Path("/storage/emulated/0/Download/AI_models/SmolLM2-360M-Instruct-iq4_nl.gguf")
MODEL_ENV = "DC_M01_360M_MODEL"
_DIGEST_LOCK = threading.Lock()
_DIGEST_CACHE: tuple[str, int, int, str] | None = None


def model_path() -> Path:
    configured = os.environ.get(MODEL_ENV)
    return Path(configured).expanduser() if configured else DEFAULT_MODEL


def model_inspect() -> dict[str, Any]:
    global _DIGEST_CACHE
    path = model_path()
    runner = ExternalLLMRunner(path)
    result = runner.inspect()
    if result["model_found"]:
        stat = path.stat()
        with _DIGEST_LOCK:
            cached = _DIGEST_CACHE
            if cached is None or cached[:3] != (str(path), stat.st_mtime_ns, stat.st_size):
                digest = hashlib.sha256()
                with path.open("rb") as model_file:
                    for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                        digest.update(chunk)
                _DIGEST_CACHE = (str(path), stat.st_mtime_ns, stat.st_size, digest.hexdigest())
            result["sha256"] = _DIGEST_CACHE[3]
    result["model_label"] = "SmolLM2-360M-Instruct IQ4_NL"
    return result


def infer(
    prompt: str,
    *,
    backend: str = "cpu",
    max_new_tokens: int = 64,
    threads: int = 4,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    """Run actual model inference. GPU selection must fail closed if no GPU exists."""
    if backend not in {"cpu", "gpu", "npu"}:
        raise ValueError("backend must be one of cpu, gpu, npu")
    runner = ExternalLLMRunner(model_path())
    extra_args: tuple[str, ...]
    if backend == "cpu":
        extra_args = ("-ngl", "0")
    elif backend == "gpu":
        executable = shutil.which("llama-cli")
        if executable is None:
            raise ModelRuntimeError("runtime_not_found:llama-cli")
        try:
            devices = subprocess.run(
                [executable, "--list-devices"], capture_output=True, text=True,
                timeout=15, check=False, shell=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ModelRuntimeError(f"gpu_device_probe_failed:{type(exc).__name__}") from exc
        device_text = (devices.stdout + "\n" + devices.stderr).strip()
        if devices.returncode != 0 or "(none)" in device_text or "Available devices:" not in device_text:
            raise ModelRuntimeError("gpu_device_not_available: llama.cpp reports no offload device")
        extra_args = ("-ngl", "all")
    else:
        raise ModelRuntimeError(
            "npu_executor_unavailable: QNN/HTP execution and model conversion "
            "are not integrated; refusing CPU fallback under an NPU label"
        )
    result = runner.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        timeout_seconds=timeout_seconds,
        threads=threads,
        extra_args=extra_args,
    )
    result.update(
        {
            "backend_requested": backend,
            "backend_actual": "cpu" if backend == "cpu" else "gpu",
            "execution_verified": True,
        }
    )
    return result


def probe_backend(backend: str) -> dict[str, Any]:
    """Exercise the requested device path with a short identical model prompt."""
    if backend not in {"cpu", "gpu", "npu"}:
        raise ValueError("backend must be one of cpu, gpu, npu")
    if backend == "npu":
        return {
            "backend": "npu",
            "state": "not_executable",
            "execution_verified": False,
            "detail": "No QNN/HTP model executor is integrated; no fake NPU result.",
        }
    executable = shutil.which("llama-cli")
    if not executable:
        return {
            "backend": backend,
            "state": "runtime_missing",
            "execution_verified": False,
            "detail": "llama-cli was not found in PATH.",
        }
    try:
        result = infer(
            "What is 12 plus 7? Give the number only.",
            backend=backend,
            max_new_tokens=24,
            threads=4,
            timeout_seconds=120,
        )
    except (ModelRuntimeError, OSError, ValueError) as exc:
        return {
            "backend": backend,
            "state": "execution_failed",
            "execution_verified": False,
            "detail": f"{type(exc).__name__}: {str(exc)[:600]}",
        }
    answer = result.get("text", "").strip()
    return {
        "backend": backend,
        "state": "execution_verified" if answer else "empty_output",
        "execution_verified": bool(answer),
        "parity_check": bool(re.search(r"(?<!\\d)19(?!\\d)", answer)),
        "answer": answer,
        "latency_ms": result.get("latency_ms"),
        "prompt_tokens_per_second": result.get("prompt_tokens_per_second"),
        "generation_tokens_per_second": result.get("generation_tokens_per_second"),
        "encoding_status": result.get("encoding_status"),
        "encoding_repair_attempted": result.get("encoding_repair_attempted"),
        "encoding_repair_succeeded": result.get("encoding_repair_succeeded"),
        "format_penalty": result.get("format_penalty"),
        "model_path": result["model_path"],
        "runtime": result["runtime"],
        "detail": "Actual GGUF generation completed; semantic exactness is reported separately.",
    }
