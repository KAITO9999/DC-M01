"""TinyCharGRU provider factory; no service-loop or learning-worker ownership here."""
from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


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
        self.native_memory_bridge = native_memory_bridge

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        action = request.get("action")
        if action == "status":
            return {
                "provider_id": "tinychargru",
                "backend": self.backend,
                "route": self.route,
                "model_id": self.model_id,
                "checkpoint": str(self.checkpoint_path),
                "turn_count": self.runtime.turn_count,
                "learning_worker": {"running": False, "owner": "learning_job_manager"},
                "context_budget": (
                    self.budget_settings.to_dict()
                    if self.budget_settings is not None else None
                ),
                "integration_contract": getattr(self, "integration_contract", None),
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
                    "action_proposal_decoder_available": bool(
                        self.action_decoder is not None and self.action_decoder.protocol_supported
                    ),
                    "action_execution_enabled": False,
                    "virtual_linux_policy_available": self.virtual_linux_policy is not None,
                    "virtual_linux_policy_mode": (
                        self.virtual_linux_policy.read()["mode"]
                        if self.virtual_linux_policy is not None else None
                    ),
                    "virtual_linux_execution_enabled": False,
                },
            }
        if action == "chat":
            prompt = request.get("prompt")
            answer = self.runtime.respond(prompt)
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
                "input_coverage": self.runtime.last_input_coverage,
                "curiosity": self.runtime.last_curiosity,
                "context_budget": {
                    "input": self.context_metrics(),
                    "output": output_diagnostics,
                    "settings": (
                        self.budget_settings.to_dict()
                        if self.budget_settings is not None else None
                    ),
                },
            }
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
                "execution_enabled": False,
                "os_sandbox_status": policy["os_sandbox_status"],
                "network_mode": policy["network_mode"],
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
    import torch

    from src.adaptive_core import KVStateCache
    from src.agent_runtime import PersistentAgentRuntime
    from src.ai.native.effective_neuron_bridge import NativeMemoryStateBridge
    from src.ai.native.model import CharTokenizer, TinyCharGRU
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

    project = Path(root).resolve()
    memory_executor, selection = create_memory_executor(
        settings.get("memory_executor", "AUTO")
    )
    checkpoint_path = project / "checkpoints" / "dc_m01_tiny.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "TinyCharGRU checkpoint is missing; run dc-m train first"
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.set_num_threads(1)
    native_memory_bridge = (
        NativeMemoryStateBridge(model, EffectiveNeuronRuntime(model.gru.hidden_size))
        if not model.attention_io_mode else None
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
        )
        last_input_budget.clear()
        last_input_budget.update({
            key: value
            for key, value in prepared.items()
            if key not in {"source_text", "intake_text", "handoff_text"}
        })
        return prepared["handoff_text"]

    canonical_store = CanonicalWeightStore(
        model, model_id=settings.get("model_id", "tiny-char-gru")
    )
    cache = KVStateCache(capacity=64)
    detected = detect_backends(run_compute_probe=True)
    configured = settings.get("configured_backend", "CPU")
    memory_first = bool(settings.get("memory_first", True))
    latent_moe_enabled = bool(
        checkpoint.get("model_config", {}).get("latent_moe_enabled", False)
    )

    if latent_moe_enabled and configured in {"GPU", "DC_GPU"}:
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

    online_learner = OnlineLearningController(model, tokenizer, checkpoint_path)
    runtime = PersistentAgentRuntime(
        infer,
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
    from src.foundations.execution.virtual_linux import VirtualLinuxPolicyStore

    virtual_linux_policy = VirtualLinuxPolicyStore(
        project / "configs" / "virtual_linux_policy.json"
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
        model_id=str(settings.get("model_id", "tiny-char-gru")),
        checkpoint_path=checkpoint_path,
        tokenizer=tokenizer,
        budget_settings=budget_settings,
        context_metrics=memory_metrics,
        action_decoder=action_decoder,
        virtual_linux_policy=virtual_linux_policy,
        native_memory_bridge=native_memory_bridge,
    )
    session.integration_contract = ModelIntegrationContract(
        provider_id="tinychargru",
        model_family="native_character_gru",
        memory_route="dc_m_native_memory_first_or_model_native",
        state_ownership="dc_m_owned_gru_hidden_state_and_checkpoint",
        training_route="native_sft_and_correction_driven_online_update",
        inference_backends=("cpu", "vulkan_tinychargru"),
        capabilities=(*DCM_SHARED_HOST_CAPABILITIES, "native_model_state", "native_checkpoint", "native_sft", "online_correction"),
    ).to_dict()
    return session
