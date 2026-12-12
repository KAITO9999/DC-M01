"""Persistent llama-server process and version-bound opaque slot-state snapshots."""
from __future__ import annotations

import base64
import json
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src.ai.external.llama_snapshot_store import SnapshotBlobStore
from src.foundations.integrity import sha256_file
from src.foundations.compute.llama_hexagon_runtime import QualcommHexagonRuntime

_GPU_DEVICE_PATTERN = re.compile(
    r"adreno|mali|radeon|geforce|nvidia|intel.*(?:gpu|graphics)|apple.*(?:gpu|metal)|vulkan.*gpu|\bgpu\b",
    re.IGNORECASE,
)
_SOFTWARE_DEVICE_PATTERN = re.compile(
    r"llvmpipe|lavapipe|swiftshader|software rasterizer|\bcpu\b",
    re.IGNORECASE,
)


def resolve_llama_backend(
    requested: str, device_listing: str, *, gpu_allowed: bool = True,
    npu_allowed: bool = True,
) -> dict[str, Any]:
    """Resolve llama.cpp layer offload from reported physical devices, never model choice."""
    requested = str(requested).upper()
    if requested not in {"AUTO", "CPU", "GPU", "NPU"}:
        raise ValueError("backend must be AUTO, CPU, GPU, or NPU")
    if requested == "NPU":
        if not npu_allowed:
            raise RuntimeError("NPU execution is blocked by compute.npu.execute feature freeze")
        npu_devices = QualcommHexagonRuntime.htp_device_ids(device_listing)
        if not npu_devices:
            raise RuntimeError("no compatible hardware NPU HTP device was reported by the native llama.cpp runtime")
        return {
            "backend_requested": requested,
            "backend_actual": "NPU",
            "device_ids": npu_devices,
            "devices": [{"id": device_id, "description": "Qualcomm Hexagon HTP"} for device_id in npu_devices],
            "reason": "explicit_hexagon_htp_device_detected",
        }

    devices: list[dict[str, str]] = []
    in_device_list = False
    for raw_line in str(device_listing).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("available devices:"):
            in_device_list = True
            continue
        if not in_device_list or line == "(none)":
            continue
        if _SOFTWARE_DEVICE_PATTERN.search(line) or not _GPU_DEVICE_PATTERN.search(line):
            continue
        if ":" in line:
            device_id, description = line.split(":", 1)
            device_id = device_id.strip()
            description = description.strip()
        else:
            device_id, description = "", line
        devices.append({"id": device_id, "description": description})

    if requested == "CPU":
        backend_actual = "CPU"
        reason = "explicit_cpu"
    elif not gpu_allowed:
        if requested == "GPU":
            raise RuntimeError("GPU execution is blocked by compute.gpu.execute feature freeze")
        backend_actual = "CPU"
        reason = "gpu_execution_blocked_by_feature_freeze"
    elif devices:
        backend_actual = "GPU"
        reason = "hardware_gpu_device_detected"
    elif requested == "GPU":
        raise RuntimeError("no compatible hardware GPU device was reported by llama.cpp")
    else:
        backend_actual = "CPU"
        reason = "no_verified_hardware_gpu_device_cpu_fallback"
    return {
        "backend_requested": requested,
        "backend_actual": backend_actual,
        "device_ids": [row["id"] for row in devices if row["id"]],
        "devices": devices,
        "reason": reason,
    }


class LlamaServerRunner:
    def __init__(
        self,
        model_path: str | Path,
        *,
        state_dir: str | Path,
        log_path: str | Path,
        context_size: int = 512,
        parallel_slots: int = 1,
        threads: int = 4,
        startup_timeout: float = 45.0,
        reasoning_mode: str = "auto",
        request_timeout: float = 90.0,
        mmproj_path: str | Path | None = None,
        mmproj_sha256: str | None = None,
        image_min_tokens: int | None = None,
        load_mode: str = "auto",
        speculative_type: str = "none",
        speculative_draft_max: int = 3,
        backend: str = "CPU",
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.state_dir = Path(state_dir).resolve()
        self.log_path = Path(log_path).resolve()
        self.context_size = self._bounded_int(context_size, "context_size", 128, 32768)
        self.parallel_slots = self._bounded_int(parallel_slots, "parallel_slots", 1, 4)
        self.threads = self._bounded_int(threads, "threads", 1, 16)
        if reasoning_mode not in {"off", "on", "auto"}:
            raise ValueError("reasoning_mode must be off, on, or auto")
        self.reasoning_mode = reasoning_mode
        if load_mode not in {"auto", "none", "mmap", "mlock", "mmap+mlock", "dio"}:
            raise ValueError("load_mode must be auto, none, mmap, mlock, mmap+mlock, or dio")
        self.load_mode = load_mode
        if speculative_type not in {"none", "draft-mtp"}:
            raise ValueError("speculative_type must be none or draft-mtp")
        self.speculative_type = speculative_type
        self.speculative_draft_max = self._bounded_int(
            speculative_draft_max, "speculative_draft_max", 1, 16,
        )
        self.mmproj_path: Path | None = None
        self.mmproj_sha256: str | None = None
        if mmproj_path is not None or mmproj_sha256 is not None:
            if not isinstance(mmproj_path, (str, Path)) or not str(mmproj_path).strip():
                raise ValueError("mmproj_path must be configured when mmproj_sha256 is provided")
            if not isinstance(mmproj_sha256, str) or len(mmproj_sha256) != 64:
                raise ValueError("mmproj_sha256 must contain 64 hexadecimal characters")
            try:
                int(mmproj_sha256, 16)
            except ValueError as exc:
                raise ValueError("mmproj_sha256 must be hexadecimal") from exc
            resolved_mmproj = Path(mmproj_path).expanduser().resolve()
            if not resolved_mmproj.is_file():
                raise FileNotFoundError(f"multimodal projector not found: {resolved_mmproj}")
            actual_mmproj_sha = sha256_file(resolved_mmproj)
            if actual_mmproj_sha != mmproj_sha256.lower():
                raise ValueError("multimodal projector SHA256 does not match")
            self.mmproj_path = resolved_mmproj
            self.mmproj_sha256 = actual_mmproj_sha
        if image_min_tokens is not None:
            if self.mmproj_path is None:
                raise ValueError("image_min_tokens requires a verified multimodal projector")
            self.image_min_tokens = self._bounded_int(
                image_min_tokens, "image_min_tokens", 1, 4096,
            )
        else:
            self.image_min_tokens = None
        self.request_timeout = max(5.0, min(float(request_timeout), 180.0))
        self.startup_timeout = max(5.0, min(float(startup_timeout), 90.0))
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")
        requested_backend = str(backend).upper()
        from src.foundations.runtime.feature_freeze import FeatureFreezeController
        freeze_policy = FeatureFreezeController()
        gpu_allowed = not freeze_policy.is_frozen("compute.gpu.execute")
        npu_allowed = not freeze_policy.is_frozen("compute.npu.execute")
        self.hexagon_runtime: QualcommHexagonRuntime | None = None
        self.process_environment: dict[str, str] | None = None
        device_listing = ""
        if requested_backend == "NPU":
            if not npu_allowed:
                resolve_llama_backend(requested_backend, "", npu_allowed=False)
            self.hexagon_runtime = QualcommHexagonRuntime.discover()
            self.executable = str(self.hexagon_runtime.server_executable)
            self.process_environment = self.hexagon_runtime.environment()
            device_listing = self.hexagon_runtime.list_devices()
        else:
            self.executable = shutil.which("llama-server")
            if not self.executable:
                raise FileNotFoundError("llama-server executable was not found")
            if gpu_allowed and requested_backend in {"AUTO", "GPU"}:
                try:
                    listed = subprocess.run(
                        [self.executable, "--list-devices"], capture_output=True,
                        text=True, timeout=15, check=False, shell=False,
                    )
                    device_listing = (listed.stdout or "") + "\n" + (listed.stderr or "")
                    if listed.returncode != 0:
                        device_listing = ""
                except (OSError, subprocess.TimeoutExpired):
                    device_listing = ""
        self.model_sha256 = sha256_file(self.model_path)
        self.backend_selection = resolve_llama_backend(
            requested_backend, device_listing, gpu_allowed=gpu_allowed, npu_allowed=npu_allowed,
        )
        self.runtime_version = self._read_version()
        self.backend_requested = self.backend_selection["backend_requested"]
        self.backend_actual = self.backend_selection["backend_actual"]
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.process = None
        self._log = None
        try:
            self._launch()
        except Exception as exc:
            if self.backend_requested != "AUTO" or self.backend_actual != "GPU":
                raise
            self.backend_actual = "CPU"
            self.backend_selection = {
                **self.backend_selection,
                "backend_actual": "CPU",
                "reason": f"gpu_startup_failed_cpu_fallback:{type(exc).__name__}",
                "startup_error": str(exc)[:300],
            }
            self._launch()

    def _launch(self) -> None:
        parallel_slots = getattr(self, "parallel_slots", 1)
        self.port = self._reserve_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._log = self.log_path.open("ab")
        try:
            command = [
                self.executable, "-m", str(self.model_path),
                "--host", "127.0.0.1", "--port", str(self.port),
                "--parallel", str(parallel_slots),
                "--slot-save-path", str(self.state_dir),
                "--threads", str(self.threads),
                "-ngl", "all" if getattr(self, "backend_actual", "CPU") in {"GPU", "NPU"} else "0", "--no-webui",
                "--load-mode", self.load_mode,
                "--reasoning", self.reasoning_mode,
            ]
            backend_selection = getattr(self, "backend_selection", {"device_ids": []})
            device_ids = backend_selection.get("device_ids", [])
            if getattr(self, "backend_actual", "CPU") in {"GPU", "NPU"} and device_ids:
                command.extend(["--device", ",".join(device_ids)])
            if parallel_slots > 1:
                command.extend(["--kv-unified-per-slot", str(self.context_size)])
            else:
                command.extend(["--ctx-size", str(self.context_size)])
            if self.mmproj_path is not None:
                command.extend(["--mmproj", str(self.mmproj_path)])
            image_min_tokens = getattr(self, "image_min_tokens", None)
            if image_min_tokens is not None:
                command.extend(["--image-min-tokens", str(image_min_tokens)])
            speculative_type = getattr(self, "speculative_type", "none")
            speculative_draft_max = getattr(self, "speculative_draft_max", 3)
            if speculative_type != "none":
                command.extend([
                    "--spec-type", speculative_type,
                    "--spec-draft-n-max", str(speculative_draft_max),
                ])
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                close_fds=True,
                env=getattr(self, "process_environment", None),
            )
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    def set_context_size(self, context_size: int) -> dict[str, Any]:
        """Restart llama-server with a bounded context size, rolling back on failure."""
        requested = self._bounded_int(context_size, "context_size", 512, 8192)
        previous = self.context_size
        if requested == previous:
            return {"changed": False, "context_size": previous, "restarted": False}
        self.close()
        self.context_size = requested
        try:
            self._launch()
        except BaseException as start_error:
            self.close()
            self.context_size = previous
            try:
                self._launch()
            except BaseException as rollback_error:
                raise RuntimeError(
                    f"context change failed and previous context {previous} could not be restored"
                ) from rollback_error
            raise RuntimeError(
                f"context change to {requested} failed; previous context {previous} was restored"
            ) from start_error
        return {
            "changed": True,
            "context_size": requested,
            "previous_context_size": previous,
            "restarted": True,
            "saved_slot_snapshots_require_matching_context": True,
        }

    @staticmethod
    def _bounded_int(value: Any, field: str, lower: int, upper: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
            raise ValueError(f"{field} must be an integer in [{lower}, {upper}]")
        return value

    def _read_version(self) -> str:
        result = subprocess.run(
            [self.executable, "--version"], capture_output=True, text=True,
            timeout=10, check=False, env=getattr(self, "process_environment", None),
        )
        return (result.stdout or result.stderr).strip().splitlines()[0][:300] if result.returncode == 0 else "unknown"

    @staticmethod
    def _reserve_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])

    def _request(self, path: str, payload: dict[str, Any] | None = None, *, method: str | None = None) -> dict[str, Any] | list[Any]:
        parsed = urlsplit(str(getattr(self, "base_url", "")))
        try:
            target_port = parsed.port
        except ValueError as exc:
            raise PermissionError("llama-server URL contains an invalid port") from exc
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "::1"}
            or target_port != int(self.port)
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise PermissionError("llama-server transport is restricted to its assigned loopback port")
        if not isinstance(path, str) or not path.startswith("/") or path.startswith("//") or any(
            char in path for char in "\r\n"
        ):
            raise ValueError("llama-server request path must be a local absolute path")
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(request, timeout=float(getattr(self, "request_timeout", 30.0))) as response:
            value = json.loads(response.read().decode("utf-8"))
        if not isinstance(value, (dict, list)):
            raise RuntimeError("llama-server returned an unexpected JSON type")  # noqa: TRY004 - malformed remote protocol response
        return value

    def count_chat_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Count the exact text-only chat-template tokens using this server's tokenizer."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise TypeError("token counting currently requires text-only message content")
        templated = self._request("/apply-template", {"messages": messages}, method="POST")
        if not isinstance(templated, dict) or not isinstance(templated.get("prompt"), str):
            raise TypeError("llama-server apply-template response is malformed")
        tokenized = self._request(
            "/tokenize", {"content": templated["prompt"], "add_special": False}, method="POST",
        )
        tokens = tokenized.get("tokens") if isinstance(tokenized, dict) else None
        if not isinstance(tokens, list) or any(
            isinstance(token, bool) or not isinstance(token, int) for token in tokens
        ):
            raise RuntimeError("llama-server tokenize response is malformed")
        return len(tokens)

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited during startup (code={self.process.returncode})")
            try:
                response = self._request("/health")
                if isinstance(response, dict) and response.get("status") == "ok":
                    slots = self._request("/slots")
                    expected_slots = getattr(self, "parallel_slots", 1)
                    if isinstance(slots, list) and len(slots) >= expected_slots:
                        return
            except (OSError, urllib.error.URLError, TimeoutError, ValueError, RuntimeError) as exc:
                last_error = exc
            time.sleep(0.25)
        raise TimeoutError(f"llama-server readiness timed out: {last_error}")

    def infer(self, prompt: str, *, max_new_tokens: int = 128) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        max_new_tokens = self._bounded_int(max_new_tokens, "max_new_tokens", 1, 256)
        started = time.perf_counter()
        response = self._request(
            "/completion",
            {
                "prompt": prompt,
                "n_predict": max_new_tokens,
                "temperature": 0.0,
                "cache_prompt": True,
                "stream": False,
            },
            method="POST",
        )
        if not isinstance(response, dict):
            raise RuntimeError("llama-server completion response was not an object")  # noqa: TRY004 - malformed remote protocol response
        text = response.get("content")
        if not isinstance(text, str):
            raise RuntimeError("llama-server completion response has no content")  # noqa: TRY004 - malformed remote protocol response
        timings = response.get("timings") if isinstance(response.get("timings"), dict) else {}
        return {
            "text": text,
            "backend_requested": getattr(self, "backend_requested", "CPU"),
            "backend_actual": getattr(self, "backend_actual", "CPU"),
            "backend_selection_reason": getattr(
                self, "backend_selection", {"reason": "legacy_test_or_cpu_default"}
            )["reason"],
            "execution_verified": True,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "tokens_predicted": response.get("tokens_predicted"),
            "tokens_evaluated": response.get("tokens_evaluated"),
            "id_slot": response.get("id_slot"),
            "timings": timings,
        }

    @staticmethod
    def _normalize_message_content(content: Any, *, allow_images: bool) -> str | list[dict[str, Any]]:
        if isinstance(content, str):
            if len(content.encode("utf-8")) > 16 * 1024:
                raise ValueError("each text chat message must be at most 16 KiB")
            return content
        if not isinstance(content, list) or not content:
            raise ValueError("message content must be text or a non-empty multimodal content list")
        normalized: list[dict[str, Any]] = []
        image_count = 0
        text_bytes = 0
        for item in content:
            if not isinstance(item, dict):
                raise TypeError("multimodal content items must be objects")
            if item.get("type") == "text":
                text = item.get("text")
                if not isinstance(text, str):
                    raise ValueError("text content item requires a string")
                text_bytes += len(text.encode("utf-8"))
                normalized.append({"type": "text", "text": text})
                continue
            if item.get("type") != "image_url":
                raise ValueError("unsupported multimodal content item type")
            image_url = item.get("image_url")
            if not isinstance(image_url, dict) or set(image_url) != {"url"}:
                raise ValueError("image_url item must contain only a data URL")
            url = image_url.get("url")
            if not isinstance(url, str) or len(url) > 12 * 1024 * 1024:
                raise ValueError("image data URL is invalid or too large")
            match = re.fullmatch(
                r"data:(image/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/]+={0,2})",
                url,
            )
            if match is None:
                raise ValueError("image_url must be a supported base64 data URL")
            try:
                decoded = base64.b64decode(match.group(2), validate=True)
            except (ValueError, base64.binascii.Error) as exc:
                raise ValueError("image data URL base64 is malformed") from exc
            if not decoded or len(decoded) > 8 * 1024 * 1024:
                raise ValueError("image payload must be between 1 byte and 8 MiB")
            if not allow_images:
                raise ValueError("image content requires a verified mmproj projector")
            image_count += 1
            normalized.append({"type": "image_url", "image_url": {"url": url}})
        if image_count > 4:
            raise ValueError("at most four images are supported per message")
        if text_bytes > 16 * 1024:
            raise ValueError("multimodal message text must be at most 16 KiB")
        return normalized

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 192,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 11,
        reasoning: str | None = None,
    ) -> dict[str, Any]:
        """Run a chat-template-aware generation; DC-M01 owns message contents and policy."""
        import math

        if not isinstance(messages, list) or not messages or len(messages) > 32:
            raise ValueError("messages must be a non-empty list containing at most 32 entries")
        normalized: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in {
                "system", "developer", "user", "assistant"
            } or "content" not in message:
                raise ValueError("messages must contain supported roles and content")
            content = self._normalize_message_content(
                message["content"], allow_images=getattr(self, "mmproj_path", None) is not None,
            )
            normalized.append({"role": message["role"], "content": content})
        max_tokens = self._bounded_int(max_tokens, "max_tokens", 1, 4096)
        top_k = self._bounded_int(top_k, "top_k", 0, 200)
        for name, value, lower, upper, lower_open in (
            ("temperature", temperature, 0.0, 2.0, False),
            ("top_p", top_p, 0.0, 1.0, True),
            ("presence_penalty", presence_penalty, -2.0, 2.0, False),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")
            if float(value) < lower or float(value) > upper or (lower_open and float(value) == lower):
                raise ValueError(f"{name} is outside its supported range")
        if isinstance(seed, bool) or not isinstance(seed, int) or not -(2**31) <= seed < 2**31:
            raise ValueError("seed must be a signed 32-bit integer")
        server_reasoning = getattr(self, "reasoning_mode", reasoning or "auto")
        if reasoning is not None and reasoning != server_reasoning:
            raise ValueError("per-request reasoning mode differs from the server's immutable mode")

        started = time.perf_counter()
        response = self._request(
            "/v1/chat/completions",
            {
                "model": self.model_path.name,
                "messages": normalized,
                "max_tokens": max_tokens,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": top_k,
                "presence_penalty": float(presence_penalty),
                "seed": seed,
                "stream": False,
            },
            method="POST",
        )
        if not isinstance(response, dict):
            raise RuntimeError("llama-server chat response was not an object")  # noqa: TRY004 - malformed remote protocol response
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError("llama-server chat response has no valid choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("llama-server chat response has no message")  # noqa: TRY004 - malformed remote protocol response
        text = message.get("content", "")
        if isinstance(text, list):
            text = "".join(
                item.get("text", "") for item in text
                if isinstance(item, dict) and isinstance(item.get("text", ""), str)
            )
        if not isinstance(text, str):
            raise RuntimeError("llama-server chat response content is not text")  # noqa: TRY004 - malformed remote protocol response
        reasoning_text = message.get("reasoning_content", message.get("reasoning", ""))
        if not isinstance(reasoning_text, str):
            reasoning_text = ""
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        return {
            "text": text,
            "reasoning_text": reasoning_text,
            "finish_reason": choice.get("finish_reason", "unknown"),
            "backend_requested": getattr(self, "backend_requested", "CPU"),
            "backend_actual": getattr(self, "backend_actual", "CPU"),
            "backend_selection_reason": getattr(
                self, "backend_selection", {"reason": "legacy_test_or_cpu_default"}
            )["reason"],
            "execution_verified": True,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "tokens_predicted": usage.get("completion_tokens"),
            "tokens_evaluated": usage.get("prompt_tokens"),
            "usage": usage,
        }

    @staticmethod
    def _safe_name(name: str) -> str:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", name):
            raise ValueError("snapshot name must contain only letters, numbers, dot, underscore or hyphen")
        return name if name.endswith(".bin") else name + ".bin"

    def _snapshot_paths(self, name: str) -> tuple[Path, Path]:
        filename = self._safe_name(name)
        state_path = (self.state_dir / filename).resolve()
        if state_path.parent != self.state_dir:
            raise ValueError("snapshot path escaped state directory")
        return state_path, state_path.with_suffix(state_path.suffix + ".json")

    def _snapshot_compatibility(self, slot_id: int) -> dict[str, Any]:
        return {
            "model_sha256": self.model_sha256,
            "mmproj_sha256": getattr(self, "mmproj_sha256", None),
            "runtime_version": self.runtime_version,
            "context_size": self.context_size,
            "slot_id": slot_id,
        }

    def save_state(
        self, name: str, *, slot_id: int = 0,
        context_fingerprint: str | None = None, session_id: str | None = None,
    ) -> dict[str, Any]:
        slot_id = self._bounded_int(slot_id, "slot_id", 0, 1024)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        raw_name = f"dcm-save-{uuid.uuid4().hex}.bin"
        raw_path = self.state_dir / raw_name
        try:
            result = self._request(
                f"/slots/{slot_id}?action=save", {"filename": raw_name}, method="POST"
            )
            if not isinstance(result, dict) or not result.get("n_written"):
                raise RuntimeError("llama-server did not confirm a non-empty slot state save")
            if not raw_path.is_file() or raw_path.stat().st_size <= 0:
                raise RuntimeError("llama-server reported a slot save but the snapshot file is missing or empty")
            snapshot_size = raw_path.stat().st_size
            reported_size = result.get("n_written")
            if (isinstance(reported_size, int) and not isinstance(reported_size, bool)
                    and reported_size != snapshot_size):
                raise RuntimeError("llama-server slot save byte count does not match the snapshot file")
            return SnapshotBlobStore(self.state_dir).save(
                name=name, raw_path=raw_path,
                compatibility=self._snapshot_compatibility(slot_id),
                context_fingerprint=context_fingerprint, session_id=session_id,
                token_count=result.get("n_saved"),
            )
        finally:
            raw_path.unlink(missing_ok=True)

    def restore_state(
        self, name: str, *, slot_id: int = 0,
        context_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        slot_id = self._bounded_int(slot_id, "slot_id", 0, 1024)
        store = SnapshotBlobStore(self.state_dir)
        if store.has_snapshot(name):
            materialized_name = f"dcm-restore-{uuid.uuid4().hex}.bin"
            materialized_path = self.state_dir / materialized_name
            try:
                metadata = store.materialize(
                    name=name, output_path=materialized_path,
                    compatibility=self._snapshot_compatibility(slot_id),
                    context_fingerprint=context_fingerprint,
                )
                result = self._request(
                    f"/slots/{slot_id}?action=restore",
                    {"filename": materialized_name}, method="POST",
                )
                if not isinstance(result, dict) or not result.get("n_restored"):
                    raise RuntimeError("llama-server did not confirm slot state restoration")
                return {
                    "metadata": metadata, "restore": result,
                    "integrity_verified": True, "context_verified": True,
                }
            finally:
                materialized_path.unlink(missing_ok=True)

        # Backward-compatible restore for pre-schema-v3 raw snapshots.
        state_path, metadata_path = self._snapshot_paths(name)
        if not state_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError("snapshot or its compatibility metadata is missing")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("snapshot compatibility metadata is malformed or unreadable") from exc
        if not isinstance(metadata, dict) or metadata.get("schema_version") not in {1, 2}:
            raise ValueError("snapshot compatibility metadata has an unsupported schema")
        expected = self._snapshot_compatibility(slot_id)
        mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
        if mismatches:
            raise ValueError(f"snapshot is incompatible with current runtime: {', '.join(mismatches)}")
        integrity_verified = False
        if metadata["schema_version"] == 2:
            expected_size = metadata.get("snapshot_file_size")
            expected_hash = metadata.get("snapshot_sha256")
            if (isinstance(expected_size, bool) or not isinstance(expected_size, int)
                    or expected_size <= 0 or not isinstance(expected_hash, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)):
                raise ValueError("snapshot integrity metadata is malformed")
            if state_path.stat().st_size != expected_size or sha256_file(state_path) != expected_hash:
                raise ValueError("snapshot integrity check failed")
            integrity_verified = True
        result = self._request(
            f"/slots/{slot_id}?action=restore", {"filename": state_path.name}, method="POST"
        )
        if not isinstance(result, dict) or not result.get("n_restored"):
            raise RuntimeError("llama-server did not confirm slot state restoration")
        return {
            "metadata": metadata, "restore": result,
            "integrity_verified": integrity_verified, "context_verified": False,
        }

    def find_state(
        self, *, context_fingerprint: str, slot_id: int = 0,
        session_id: str | None = None,
    ) -> dict[str, Any] | None:
        slot_id = self._bounded_int(slot_id, "slot_id", 0, 1024)
        return SnapshotBlobStore(self.state_dir).find(
            compatibility=self._snapshot_compatibility(slot_id),
            context_fingerprint=context_fingerprint, session_id=session_id,
        )

    def erase_slot(self, slot_id: int = 0) -> dict[str, Any]:
        slot_id = self._bounded_int(slot_id, "slot_id", 0, 1024)
        result = self._request(f"/slots/{slot_id}?action=erase", {}, method="POST")
        if not isinstance(result, dict):
            raise RuntimeError("llama-server slot erase returned an unexpected response")  # noqa: TRY004 - malformed remote protocol response
        return result

    def delete_state(self, name: str) -> dict[str, Any]:
        removed = SnapshotBlobStore(self.state_dir).delete(name)["deleted"]
        state_path, metadata_path = self._snapshot_paths(name)
        for path in (state_path, metadata_path):
            if path.exists():
                path.unlink()
                removed.append(path.name)
        return {"deleted": removed}

    def status(self) -> dict[str, Any]:
        return {
            "running": self.process.poll() is None,
            "port": self.port,
            "model_path": str(self.model_path),
            "model_sha256": self.model_sha256,
            "mmproj_path": str(self.mmproj_path) if getattr(self, "mmproj_path", None) else None,
            "mmproj_sha256": getattr(self, "mmproj_sha256", None),
            "runtime_version": self.runtime_version,
            "context_size": self.context_size,
            "parallel_slots": getattr(self, "parallel_slots", 1),
            "request_timeout_seconds": getattr(self, "request_timeout", 30.0),
            "reasoning_mode": getattr(self, "reasoning_mode", "auto"),
            "load_mode": getattr(self, "load_mode", "auto"),
            "speculative_type": getattr(self, "speculative_type", "none"),
            "speculative_draft_max": getattr(self, "speculative_draft_max", 3),
            "slot_state_supported": True,
            "state_dir": str(self.state_dir),
        }

    def close(self) -> None:
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        log = getattr(self, "_log", None)
        if log is not None and not log.closed:
            log.close()
