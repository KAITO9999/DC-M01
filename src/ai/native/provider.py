"""Native model provider factory; no service-loop or learning-worker ownership here."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import platform
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


class _HNetOnlineLogitsAdapter:
    """Expose HNetLite's logits to the tensor-only online-learning contract."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def __call__(self, input_ids):
        return self.model(input_ids).logits

    def parameters(self, *args, **kwargs):
        return self.model.parameters(*args, **kwargs)

    def state_dict(self, *args, **kwargs):
        return self.model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, *args, **kwargs):
        return self.model.load_state_dict(state_dict, *args, **kwargs)

    def train(self, mode: bool = True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self


class NativeProviderSession:
    def __init__(
        self,
        runtime,
        *,
        backend: str,
        route: str,
        model_id: str,
        checkpoint_path: Path,
        tokenizer=None,
        budget_settings=None,
        context_metrics: Callable[[], dict[str, Any]] | None = None,
        web_search=None,
        action_decoder=None,
        virtual_linux_policy=None,
        virtual_linux_executor=None,
        awareness_provider: Callable[[], dict[str, Any]] | None = None,
        resource_feedback_controller=None,
        resource_execution_controller=None,
        native_memory_bridge=None,
    ) -> None:
        self.runtime = runtime
        self.backend = backend
        self.route = route
        self.model_id = model_id
        self.checkpoint_path = checkpoint_path
        self.tokenizer = tokenizer
        self.budget_settings = budget_settings
        self.context_metrics = context_metrics or (dict)
        self.web_search = web_search
        self.action_decoder = action_decoder
        self.virtual_linux_policy = virtual_linux_policy
        self.virtual_linux_executor = virtual_linux_executor
        self.awareness_provider = awareness_provider
        self.resource_feedback_controller = resource_feedback_controller
        self.resource_execution_controller = resource_execution_controller
        self.native_memory_bridge = native_memory_bridge

    def _runtime_awareness(self) -> dict[str, Any]:
        from src.foundations.execution.resource_awareness import build_runtime_awareness
        if self.awareness_provider is None:
            return build_runtime_awareness()
        try:
            snapshot = self.awareness_provider()
            if not isinstance(snapshot, dict):
                raise TypeError("awareness provider must return a dictionary")
            return snapshot
        except Exception as exc:  # noqa: BLE001 - telemetry must not break inference or status.
            return build_runtime_awareness(
                thinking={"phase": "unknown", "telemetry_error": type(exc).__name__},
            )

    def evaluate_resource_feedback(self, **trusted_host_feedback: Any) -> dict[str, Any]:
        """Evaluate a host-verified task outcome; never accept model self-verification."""
        if self.resource_feedback_controller is None:
            raise RuntimeError("resource feedback controller is not configured")
        result = self.resource_feedback_controller.evaluate(**trusted_host_feedback)
        feedback_store = getattr(self.runtime, "feedback_store", None)
        if feedback_store is not None:
            feedback_store.record(
                "resource_efficiency_feedback",
                max(-1.0, min(1.0, float(result["net_reward"]))),
                details=result,
            )
            result["persisted_to_feedback_history"] = True
        else:
            result["persisted_to_feedback_history"] = False
        result["learning_effect"] = "recorded_for_future_context; no automatic weight update"
        return result

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        action = request.get("action")
        if action == "status":
            policy_controller = getattr(self.runtime, "generation_policy_controller", None)
            policy_describe = getattr(policy_controller, "describe", None)
            action_protocol_status = (
                self.action_decoder.diagnose()
                if self.action_decoder is not None
                else {
                    "status": "decoder_unavailable",
                    "reason_code": "ACTION_DECODER_NOT_CONFIGURED",
                    "execution_performed": False,
                }
            )
            return {
                "provider_id": "tinychargru",
                "backend": self.backend,
                "route": self.route,
                "model_id": self.model_id,
                "checkpoint": str(self.checkpoint_path),
                "action_protocol_status": action_protocol_status,
                "turn_count": self.runtime.turn_count,
                "generation_policy": policy_describe() if callable(policy_describe) else None,
                "learning_worker": {"running": False, "owner": "learning_job_manager"},
                "context_budget": (
                    self.budget_settings.to_dict()
                    if self.budget_settings is not None else None
                ),
                "integration_contract": getattr(self, "integration_contract", None),
                "runtime_awareness": self._runtime_awareness(),
                "resource_feedback_available": self.resource_feedback_controller is not None,
                "resource_execution_control": (
                    self.resource_execution_controller.describe()
                    if self.resource_execution_controller is not None else {"enabled": False}
                ),
                "native_memory_state_bridge": (
                    {**self.native_memory_bridge.describe(),
                     "active_for_inference": self.backend in {"CPU", "DC_CPU"} and self.route == "DC_MEMORY"}
                    if self.native_memory_bridge is not None else None
                ),
                "host_tool_capabilities": {
                    "readonly_web_search": True,
                    "direct_http": False,
                    "destination_fetch": False,
                    "downloads": False,
                    "shell_execution": False,
                    "model_tool_selection_connected": False,
                    "action_proposal_decoder_available": action_protocol_status.get("status") == "ready",
                    "action_execution_enabled": False,
                    "virtual_linux_policy_available": self.virtual_linux_policy is not None,
                    "virtual_linux_policy_mode": (
                        self.virtual_linux_policy.read()["mode"]
                        if self.virtual_linux_policy is not None else None
                    ),
                    "virtual_linux_execution_enabled": bool(
                        self.virtual_linux_policy is not None
                        and self.virtual_linux_policy.read()["execution_enabled"]
                    ),
                    "virtual_linux_command_gateway_available": self.virtual_linux_executor is not None,
                    "virtual_linux_autonomous_dispatch_connected": False,
                    "virtual_linux_os_sandbox_verified": False,
                    "virtual_linux_security_posture": "application_policy_only_not_a_security_boundary",
                },
            }
        if action == "resource_awareness":
            from src.foundations.execution.resource_awareness import (
                model_context_compatibility,
            )
            snapshot = self._runtime_awareness()
            return {
                "runtime_awareness": snapshot,
                "model_conditioning": model_context_compatibility(snapshot, self.tokenizer),
            }
        if action == "chat":
            prompt = request.get("prompt")
            from src.foundations.execution.resource_awareness import (
                format_awareness_context,
                model_context_compatibility,
            )
            awareness_before = self._runtime_awareness()
            conditioning = model_context_compatibility(awareness_before, self.tokenizer)
            runtime_context = None
            if conditioning["ready"]:
                runtime_context = format_awareness_context(awareness_before)
                try:
                    respond_parameters = inspect.signature(self.runtime.respond).parameters
                except (TypeError, ValueError):
                    respond_parameters = {}
                if "runtime_context" not in respond_parameters:
                    runtime_context = None
                    conditioning = {**conditioning, "ready": False, "status": "runtime_context_api_unavailable"}
            from contextlib import nullcontext
            execution_slot = (
                self.resource_execution_controller.execution_slot()
                if self.resource_execution_controller is not None else nullcontext(None)
            )
            with execution_slot as resource_control:
                answer = (
                    self.runtime.respond(prompt, runtime_context=runtime_context)
                    if runtime_context is not None else self.runtime.respond(prompt)
                )
            output_diagnostics = None
            if self.tokenizer is not None and self.budget_settings is not None:
                from src.context_compression import workbench_compress_output

                output_diagnostics = workbench_compress_output(
                    answer,
                    prompt if isinstance(prompt, str) else "",
                    tokenizer=self.tokenizer,
                    output_tokens=self.budget_settings.output_tokens,
                    draft_leverage=self.budget_settings.output_draft_leverage,
                    max_leverage=self.budget_settings.max_leverage,
                )
                answer = output_diagnostics["text"]
            return {
                "answer": answer,
                "provider_id": "tinychargru",
                "resource_control": resource_control,
                "input_coverage": self.runtime.last_input_coverage,
                "curiosity": self.runtime.last_curiosity,
                "runtime_awareness": self._runtime_awareness(),
                "runtime_awareness_conditioning": conditioning,
                "context_budget": {
                    "input": self.context_metrics(),
                    "output": output_diagnostics,
                    "settings": (
                        self.budget_settings.to_dict()
                        if self.budget_settings is not None else None
                    ),
                },
            }
        if action == "action_protocol_status":
            unexpected = set(request) - {"action"}
            if unexpected:
                raise PermissionError(
                    f"action protocol status rejects unexpected fields: {sorted(unexpected)}"
                )
            if self.action_decoder is None:
                return {
                    "status": "decoder_unavailable",
                    "reason_code": "ACTION_DECODER_NOT_CONFIGURED",
                    "execution_performed": False,
                }
            return self.action_decoder.diagnose()

        if action == "propose_action":
            allowed = {"action", "request", "max_new_tokens"}
            unexpected = set(request) - allowed
            if unexpected:
                raise PermissionError(
                    f"action proposal rejects unexpected fields: {sorted(unexpected)}"
                )
            if self.action_decoder is None:
                return {
                    "status": "decoder_unavailable",
                    "reason_code": "ACTION_DECODER_NOT_CONFIGURED",
                    "execution_performed": False,
                }
            from contextlib import nullcontext
            execution_slot = (
                self.resource_execution_controller.execution_slot()
                if self.resource_execution_controller is not None else nullcontext(None)
            )
            with execution_slot:
                return self.action_decoder.propose(
                    request.get("request", ""),
                    max_new_tokens=request.get("max_new_tokens", 256),
                )
        if action == "virtual_linux_plan":
            allowed = {"action", "command"}
            unexpected = set(request) - allowed
            if unexpected:
                raise PermissionError(
                    f"virtual Linux policy rejects unexpected fields: {sorted(unexpected)}"
                )
            if self.virtual_linux_policy is None:
                return {"status": "unavailable", "reason_code": "VIRTUAL_LINUX_POLICY_NOT_CONFIGURED"}
            return self.virtual_linux_policy.decide(request.get("command", ""))

        if action == "virtual_linux_execute":
            allowed = {"action", "command", "cwd", "timeout_seconds"}
            unexpected = set(request) - allowed
            if unexpected:
                raise PermissionError(
                    f"virtual Linux execution rejects unexpected fields: {sorted(unexpected)}"
                )
            if self.virtual_linux_executor is None:
                return {"status": "unavailable", "reason_code": "VIRTUAL_LINUX_EXECUTOR_NOT_CONFIGURED"}
            command = request.get("command")
            if not isinstance(command, str):
                raise ValueError("virtual Linux command must be text")
            return self.virtual_linux_executor.execute(
                command,
                cwd=request.get("cwd"),
                timeout_seconds=request.get("timeout_seconds"),
            )

        if action == "virtual_linux_policy":
            allowed = {"action", "mode"}
            unexpected = set(request) - allowed
            if unexpected:
                raise PermissionError(
                    f"virtual Linux settings reject unexpected fields: {sorted(unexpected)}"
                )
            if self.virtual_linux_policy is None:
                return {"status": "unavailable", "reason_code": "VIRTUAL_LINUX_POLICY_NOT_CONFIGURED"}
            mode = request.get("mode")
            policy = (
                self.virtual_linux_policy.set_mode(mode)
                if mode is not None
                else self.virtual_linux_policy.read()
            )
            return {
                "mode": policy["mode"],
                "execution_enabled": policy["execution_enabled"],
                "permissions": dict(policy["permissions"]),
                "resource_limits": dict(policy["resource_limits"]),
                "os_sandbox_status": policy["os_sandbox_status"],
                "network_mode": policy["network_mode"],
                "security_posture": "application_policy_only_not_a_security_boundary",
            }

        if action == "web_search":
            from src.ai.native.lightweight_web_search import LightweightWebSearch
            allowed = {"action", "query", "max_results"}
            unexpected = set(request) - allowed
            if unexpected:
                raise PermissionError(
                    f"read-only search rejects non-query fields: {sorted(unexpected)}"
                )
            search = self.web_search or LightweightWebSearch()
            return search.search(
                request.get("query", ""),
                wifi_capacity_bytes_per_second=512 * 1024,
                max_results=request.get("max_results", 5),
                operation="search",
                input_surface="search_query",
            )
        if action == "correct":
            return {"correction": self.runtime.correct_last_answer(request.get("answer", ""))}
        if action == "feedback":
            value = request.get("positive")
            if not isinstance(value, bool):
                raise ValueError("feedback positive must be a boolean")
            return {"feedback": self.runtime.record_feedback(value)}
        raise ValueError(f"unsupported provider action: {action}")

    def close(self) -> None:
        self.runtime.close()


def create_session(*, settings: dict[str, Any], root: str | Path = ROOT) -> NativeProviderSession:
    project = Path(root).resolve()
    from src.foundations.execution.sandbox_profile import (
        host_capacity,
        validate_sandbox_profile,
    )
    sandbox_profile_path = project / "configs" / "sandbox_profile.json"
    raw_resource_profile = json.loads(sandbox_profile_path.read_text(encoding="utf-8"))
    resource_profile = validate_sandbox_profile(
        raw_resource_profile.get("profile", {}), host_capacity(project),
    )["profile"]
    cpu_threads = int(resource_profile["cpu_cores"])
    from src.foundations.execution.cpu_thread_budget import (
        configure_cpu_thread_budget,
        cpu_thread_environment,
        get_cpu_thread_budget,
    )
    configure_cpu_thread_budget(cpu_threads)
    cpu_budget = get_cpu_thread_budget()
    os.environ.update(cpu_thread_environment(cpu_threads))

    import torch

    from src.adaptive_core import KVStateCache
    from src.agent_runtime import PersistentAgentRuntime
    from src.ai.native.effective_neuron_bridge import NativeMemoryStateBridge
    from src.ai.native.model import ByteTokenizer, CharTokenizer, TinyCharGRU
    from src.ai.native.online_learning import OnlineLearningController
    from src.canonical_weights import CanonicalWeightStore
    from src.foundations.compute.effective_neuron_runtime import EffectiveNeuronRuntime
    from src.foundations.compute.executor import create_memory_executor
    from src.foundations.learning.memory import FeedbackHistoryStore
    from src.foundations.runtime.context_budget import (
        ContextBudgetSettings,
        estimate_memory_usage,
    )
    from src.markdown_history_cache import MarkdownHistoryCache
    from src.runtime_backends import detect_backends, resolve_backend

    memory_executor, selection = create_memory_executor(
        settings.get("memory_executor", "AUTO")
    )
    checkpoint_path = project / "checkpoints" / "dc_m01_tiny.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "TinyCharGRU checkpoint is missing; run dc-m train first"
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    is_hnet_model = checkpoint.get("architecture") == "HNetLiteSharedGRU"
    if is_hnet_model:
        from src.ai.native.hnet_lite import HNetLite

        if (checkpoint.get("schema_version") != 3
                or checkpoint.get("architecture_version") != 2
                or checkpoint.get("tokenizer_kind") != "byte"):
            raise ValueError("active H-Net checkpoint schema/architecture/tokenizer is incompatible")
        tokenizer = ByteTokenizer()
        if checkpoint.get("tokenizer_vocab") != tokenizer.id_to_char:
            raise ValueError("active H-Net checkpoint must use the canonical 260-entry byte vocabulary")
        raw_config = checkpoint.get("model_config", {})
        if (raw_config.get("recurrent_core") != "single_shared_gru"
                or raw_config.get("dechunk_method") != "causal_ema"):
            raise ValueError("active H-Net checkpoint does not match the shared-GRU/EMA architecture")
        model = HNetLite(
            vocab_size=int(raw_config["vocab_size"]),
            embedding_dim=int(raw_config["embedding_dim"]),
            hidden_dim=int(raw_config["hidden_dim"]),
            boundary_threshold=float(raw_config["boundary_threshold"]),
            boundary_target_density=float(raw_config["boundary_target_density"]),
            boundary_aux_coefficient=float(raw_config["boundary_aux_coefficient"]),
        )
    else:
        tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
        model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    torch.set_num_threads(cpu_threads)
    # H-Net's state is hierarchical (encoder/main/dechunk/decoder); the
    # TinyCharGRU-only bridge must not mislabel its encoder state as the full state.
    native_memory_bridge = (
        None if is_hnet_model else (
            NativeMemoryStateBridge(model, EffectiveNeuronRuntime(model.gru.hidden_size))
            if not model.attention_io_mode else None
        )
    )

    budget_settings = ContextBudgetSettings.from_mapping(
        settings.get("context_budget", checkpoint.get("context_budget", {}))
    )
    last_input_budget: dict[str, Any] = {}

    def prepare_prompt(raw_prompt: str) -> str:
        from src.context_compression import prepare_intake_context

        prepared = prepare_intake_context(
            raw_prompt,
            raw_prompt,
            tokenizer=tokenizer,
            budget_settings=budget_settings,
            selection_strategy=settings.get("context_selection_strategy", "paragraph"),
        )
        last_input_budget.clear()
        last_input_budget.update({
            key: value
            for key, value in prepared.items()
            if key not in {"source_text", "intake_text", "handoff_text"}
        })
        return prepared["handoff_text"]

    canonical_store = CanonicalWeightStore(
        model,
        model_id=settings.get("model_id", "hnet-byte-gru" if is_hnet_model else "tiny-char-gru"),
    )
    cache = KVStateCache(capacity=64)
    detected = detect_backends(run_compute_probe=True)
    configured = settings.get("configured_backend", "CPU")
    memory_first = bool(settings.get("memory_first", True))
    latent_moe_enabled = bool(
        checkpoint.get("model_config", {}).get("latent_moe_enabled", False)
    )

    if is_hnet_model and configured in {"GPU", "DC_GPU", "NPU"}:
        # H-Net requires routing, chunk compaction and EMA dechunking; the
        # current Vulkan GRU/NPU adapters execute none of those operations.
        backend = "DC_CPU" if memory_first else "CPU"
        print(
            "H-Net architecture is not supported by the current GRU accelerator adapters; using CPU.",
            file=sys.stderr,
            flush=True,
        )
    elif latent_moe_enabled and configured in {"GPU", "DC_GPU"}:
        # The current Vulkan GRU adapter does not execute the learned expert router.
        backend = "DC_CPU" if memory_first else "CPU"
        print(
            "MoE checkpoint requires the native expert-aware route; Vulkan GRU backend bypasses experts, using CPU.",
            file=sys.stderr,
            flush=True,
        )
    elif configured == "NPU":
        backend = "DC_CPU" if memory_first else "CPU"
        print("NPU推論器は未接続のためCPUを使用します。", file=sys.stderr, flush=True)
    else:
        backend = resolve_backend(
            configured, detected, bool(settings.get("user_selected_backend", False))
        )["effective_backend"]

    draft_tokens = budget_settings.workbench_draft_tokens

    if memory_first:
        def cpu_infer(prompt: str) -> str:
            prepared_prompt = prepare_prompt(prompt)
            return model.generate_cached(
                prepared_prompt,
                tokenizer,
                max_new_tokens=draft_tokens,
                state_cache=cache,
                state_observer=(
                    native_memory_bridge.observe_gru_hidden
                    if native_memory_bridge is not None else None
                ),
            )
    else:
        def cpu_infer(prompt: str) -> str:
            prepared_prompt = prepare_prompt(prompt)
            return model.generate(
                prepared_prompt,
                tokenizer,
                max_new_tokens=draft_tokens,
            )

    infer = cpu_infer
    if backend in {"GPU", "DC_GPU"}:
        try:
            from src.vulkan_gru_backend import generate as vulkan_generate

            def gpu_infer(prompt: str) -> str:
                nonlocal backend
                try:
                    prepared_prompt = prepare_prompt(prompt)
                    return vulkan_generate(
                        prepared_prompt,
                        max_new_tokens=draft_tokens,
                        canonical_store=canonical_store,
                        tokenizer=tokenizer,
                    )[0]
                except Exception as exc:  # noqa: BLE001 - bounded accelerator fallback.
                    backend = "DC_CPU" if memory_first else "CPU"
                    print(
                        f"GPU推論失敗。CPUへ切替: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    return cpu_infer(prompt)

            infer = gpu_infer
        except Exception as exc:  # noqa: BLE001 - bounded accelerator fallback.
            backend = "DC_CPU" if memory_first else "CPU"
            print(
                f"GPU経路を初期化できないためCPUを使用します: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    infer_batch = None
    configured_batch_size = settings.get("gpu_batch_size", 8)
    if isinstance(configured_batch_size, bool) or not isinstance(configured_batch_size, int):
        configured_batch_size = 8
    configured_batch_size = max(1, min(128, configured_batch_size))
    if backend in {"GPU", "DC_GPU"} and not is_hnet_model and not model.attention_io_mode and not latent_moe_enabled and draft_tokens <= 128:
        try:
            from src.vulkan_gru_batch_backend import (
                generate_batch as vulkan_generate_batch,
            )

            def gpu_infer_batch(prompts: list[str]) -> list[str]:
                prepared_prompts = [prepare_prompt(prompt) for prompt in prompts]
                rows = vulkan_generate_batch(
                    prepared_prompts,
                    max_new_tokens=draft_tokens,
                    canonical_store=canonical_store,
                    tokenizer=tokenizer,
                    require_hardware_gpu=True,
                )
                return [answer for answer, _details in rows]

            infer_batch = gpu_infer_batch
        except Exception as exc:  # noqa: BLE001 -- batching remains optional and falls back to single inference.
            print(f"GPUバッチ推論を初期化できません: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    elif backend in {"GPU", "DC_GPU"}:
        print(
            "GPUバッチ推論はモデル構成または出力上限に非対応のため無効です。",
            file=sys.stderr,
            flush=True,
        )

    from src.context_compression import token_coverage
    memory_action_requested = bool(settings.get("model_memory_actions_enabled", False))
    from src.foundations.memory.model_actions import memory_action_instruction
    memory_action_supported = token_coverage(
        memory_action_instruction() + '<dcm_memory_actions>{"actions":[]}</dcm_memory_actions>',
        tokenizer,
    ).get("unknown_count") == 0
    model_memory_actions_enabled = memory_action_requested and memory_action_supported
    if memory_action_requested and not memory_action_supported:
        print("モデル語彙がメモリアクション形式に非対応のため、モデル主導メモリ操作を無効化しました。", file=sys.stderr, flush=True)

    online_model = _HNetOnlineLogitsAdapter(model) if is_hnet_model else model
    online_learner = OnlineLearningController(online_model, tokenizer, checkpoint_path)
    runtime = PersistentAgentRuntime(
        infer,
        infer_batch=infer_batch,
        batch_size=configured_batch_size,
        model_memory_actions_enabled=model_memory_actions_enabled,
        memory_first=memory_first,
        online_learner=online_learner,
        feedback_store=FeedbackHistoryStore(project / "memory" / "private_learning"),
        markdown_cache=MarkdownHistoryCache(project / "memory" / "md_cache"),
        tokenizer=tokenizer,
        memory_executor=memory_executor,
        curiosity_enabled=bool(settings.get("curiosity_enabled", False)),
        curiosity_budget=settings.get("curiosity_budget", 1),
        curiosity_directory=project / "memory",
    )
    route = "DC_MEMORY" if runtime.memory_first else "MODEL_NATIVE"
    print(
        f"DC-M01 provider ready / backend={backend} / route={route} / memory_executor={selection['backend']}",
        flush=True,
    )

    def memory_metrics() -> dict[str, Any]:
        total_memory = None
        if hasattr(os, "sysconf"):
            try:
                total_memory = int(
                    os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                )
            except (OSError, ValueError, TypeError):
                total_memory = None
        return {
            **last_input_budget,
            "memory_estimate": estimate_memory_usage(
                model,
                context_tokens=budget_settings.context_tokens,
                total_memory_bytes=total_memory,
            ),
        }

    from src.ai.model_contract import (
        DCM_SHARED_HOST_CAPABILITIES,
        ModelIntegrationContract,
    )
    from src.foundations.execution.resource_awareness import build_runtime_awareness
    from src.foundations.execution.resource_feedback import ResourceFeedbackController
    from src.foundations.execution.sandbox_profile import (
        host_capacity,
        validate_sandbox_profile,
    )
    from src.foundations.execution.virtual_linux import VirtualLinuxPolicyStore
    from src.foundations.execution.virtual_linux_runner import (
        VirtualLinuxCommandExecutor,
    )

    virtual_linux_policy = VirtualLinuxPolicyStore(
        project / "configs" / "virtual_linux_policy.json"
    )
    virtual_linux_workspace = project / virtual_linux_policy.read()["workspace_root"]
    sandbox_profile_path = project / "configs" / "sandbox_profile.json"

    def validated_resource_profile() -> dict[str, Any]:
        raw_profile = json.loads(sandbox_profile_path.read_text(encoding="utf-8"))
        return validate_sandbox_profile(
            raw_profile.get("profile", {}), host_capacity(virtual_linux_workspace),
        )

    virtual_linux_executor = VirtualLinuxCommandExecutor(
        virtual_linux_policy,
        virtual_linux_workspace,
        resource_profile_provider=lambda: validated_resource_profile()["profile"],
    )
    resource_feedback_controller = ResourceFeedbackController()
    from src.foundations.execution.resource_runtime import (
        ResourceAwareExecutionController,
    )
    resource_execution_controller = ResourceAwareExecutionController(
        project, max_worker_slots=cpu_threads, budget=cpu_budget,
    )
    checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    def runtime_awareness() -> dict[str, Any]:
        try:
            profile_state = validated_resource_profile()
            capacity = profile_state["capacity"]
            requested_profile = profile_state["profile"]
        except Exception as exc:  # noqa: BLE001 - unavailable capacity is represented, not fabricated.
            capacity = {}
            requested_profile = None
            profile_error = type(exc).__name__
        else:
            profile_error = None
        total_memory_mb = None
        try:
            total_memory_mb = int(
                os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 * 1024)
            )
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        cpu_frequency_mhz = None
        for frequency_path in (
            Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
            Path("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_cur_freq"),
        ):
            try:
                cpu_frequency_mhz = int(frequency_path.read_text().strip()) / 1000.0
                break
            except (OSError, ValueError):
                continue
        bridge_description = native_memory_bridge.describe() if native_memory_bridge is not None else None
        effective_state = (
            bridge_description.get("effective_neuron", {})
            if isinstance(bridge_description, dict) else {}
        )
        model_state = {
            "model_id": str(settings.get("model_id", "tiny-char-gru")),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_path": str(checkpoint_path),
            "tokenizer_type": type(tokenizer).__name__,
            "vocab_size": int(tokenizer.vocab_size),
            "embedding_dim": int(model.embedding.embedding_dim),
            "hidden_dim": int(model.gru.hidden_size),
            "recurrent_layers": int(model.gru.num_layers),
            "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
            "device": str(model.embedding.weight.device),
            "dtype": str(model.embedding.weight.dtype),
            "training_mode": bool(model.training),
            "attention_io_mode": bool(model.attention_io_mode),
            "backend": backend,
            "route": route,
            "checkpoint_mutation_by_awareness": False,
        }
        memory_state = {
            "kv_state_cache": {"size": cache.size, "capacity": cache.capacity},
            "markdown_history": {
                "active_session_bytes": runtime.markdown_cache.active_session_bytes(),
                "entry_count": len(runtime.markdown_cache.list_entries()),
            },
            "native_memory_state": ({
                "state_domains_are_distinct": bridge_description.get("state_domains_are_distinct"),
                "gru_hidden_shape": bridge_description.get("gru_hidden_shape"),
                "model_signature": bridge_description.get("model_signature"),
                "effective_neuron": {
                    "neuron_count": effective_state.get("neuron_count"),
                    "edge_count": effective_state.get("edge_count"),
                    "resident_bytes": effective_state.get("resident_bytes"),
                    "state_counts": effective_state.get("state_counts"),
                    "topology_version": effective_state.get("topology_version"),
                    "state_version": effective_state.get("state_version"),
                },
            } if isinstance(bridge_description, dict) else None),
            "memory_executor_backend": selection.get("backend"),
        }
        cognition_state = {
            "input_coverage": runtime.last_input_coverage,
            "curiosity_state": runtime.last_curiosity,
            "last_resource_feedback": resource_feedback_controller.last_result,
            "context_budget": memory_metrics(),
            "reasoning_state_visibility": "structured_metrics_only",
        }
        thinking_state = {
            "phase": "idle",
            "turn_count": int(runtime.turn_count),
            "task_plan_state": "not_connected",
            "decision_trace": "host_observed_state_only",
            "private_chain_of_thought_collected": False,
            "reasoning_budget_tokens": int(budget_settings.workbench_draft_tokens),
        }
        device_state = {
            "os": platform.system(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": capacity.get("online_cpu_count"),
            "cpu_frequency_mhz": cpu_frequency_mhz,
            "memory_total_mb": total_memory_mb,
            "memory_available_mb": capacity.get("available_memory_mb"),
            "storage_free_mb": capacity.get("free_disk_mb"),
            "gpu": {
                "status": "unverified" if backend in {"GPU", "DC_GPU"} else "not_selected_or_unavailable",
                "backend": backend if backend in {"GPU", "DC_GPU"} else None,
                "memory_mb": capacity.get("gpu_memory_mb"),
            },
            "npu": {"status": "not_integrated", "memory_mb": None},
            "requested_resource_profile": requested_profile,
            "cpu_thread_budget": {
                "max_threads": cpu_threads,
                "active_slots": cpu_budget.active_slots,
                "scope": "cooperating_worker_pools_in_this_provider_process",
            },
            "resource_profile_error": profile_error,
            "resource_profile_enforcement": "per_process_rlimits_cpu_affinity_and_thread_pool_limits_best_effort",
            "aggregate_storage_quota": False,
            "network_isolation": False,
        }
        return build_runtime_awareness(
            thinking=thinking_state, cognition=cognition_state,
            memory=memory_state, model=model_state, device=device_state,
        )

    from src.ai.native.action_decoder import NativeActionDecoder
    from src.foundations.execution.trace_store import VerifiedToolTraceStore

    trace_path = project / "logs" / "native_action_traces.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    action_decoder = NativeActionDecoder(
        model,
        tokenizer,
        VerifiedToolTraceStore(trace_path),
    )

    session = NativeProviderSession(
        runtime,
        backend=backend,
        route=route,
        model_id=str(settings.get("model_id", "hnet-byte-gru" if is_hnet_model else "tiny-char-gru")),
        checkpoint_path=checkpoint_path,
        tokenizer=tokenizer,
        budget_settings=budget_settings,
        context_metrics=memory_metrics,
        action_decoder=action_decoder,
        virtual_linux_policy=virtual_linux_policy,
        virtual_linux_executor=virtual_linux_executor,
        awareness_provider=runtime_awareness,
        resource_feedback_controller=resource_feedback_controller,
        resource_execution_controller=resource_execution_controller,
        native_memory_bridge=native_memory_bridge,
    )
    session.integration_contract = ModelIntegrationContract(
        provider_id="tinychargru",
        model_family="native_hnet_byte_gru" if is_hnet_model else "native_character_gru",
        memory_route="dc_m_native_memory_first_or_model_native",
        state_ownership=(
            "dc_m_owned_hierarchical_hnet_state_and_checkpoint"
            if is_hnet_model else "dc_m_owned_gru_hidden_state_and_checkpoint"
        ),
        training_route=(
            "hnet_byte_candidate_training_and_online_correction"
            if is_hnet_model else "native_sft_and_correction_driven_online_update"
        ),
        inference_backends=("cpu",) if is_hnet_model else ("cpu", "vulkan_tinychargru"),
        capabilities=(
            *DCM_SHARED_HOST_CAPABILITIES,
            "native_model_state",
            "native_checkpoint",
            "hnet_byte_training" if is_hnet_model else "native_sft",
            "online_correction",
        ),
    ).to_dict()
    return session
