"""External llama.cpp provider factory using a persistent loopback server."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.ai.external.dcm_memory_runtime import DCM01MemoryRuntime
from src.ai.external.llama_inference import model_inspect
from src.ai.external.llama_server import LlamaServerRunner
from src.ai.external.memory_runtime import SmolMemoryRuntime
from src.ai.external.model_profile import load_model_profile
from src.ai.model_contract import DCM_SHARED_HOST_CAPABILITIES, ModelIntegrationContract
from src.foundations.execution.tool_gateway import (
    CommandToolRunner,
    FileToolSandbox,
    RemoteToolAdapter,
    ToolAuthorizationError,
)
from src.foundations.runtime.feature_freeze import (
    FeatureFreezeController,
    FeatureFrozenError,
)
from src.markdown_history_cache import MarkdownHistoryCache


class ExternalProviderSession:
    def __init__(
        self,
        runner: LlamaServerRunner,
        runtime: Any,
        provider_id: str,
        *,
        web_search=None,
        context_profile_path: str | Path | None = None,
        file_tools: FileToolSandbox | None = None,
        command_tools: CommandToolRunner | None = None,
        remote_tools: RemoteToolAdapter | None = None,
        freeze_policy: FeatureFreezeController | None = None,
    ) -> None:
        self.runner = runner
        self.runtime = runtime
        self.provider_id = provider_id
        self.web_search = web_search
        self.context_profile_path = Path(context_profile_path).resolve() if context_profile_path else None
        self.file_tools = file_tools
        self.command_tools = command_tools or CommandToolRunner()
        self.remote_tools = remote_tools
        self.freeze_policy = freeze_policy or FeatureFreezeController()

    def _require_model_tool_dispatch(self) -> None:
        try:
            self.freeze_policy.require_enabled("agent.autonomous_tools")
        except FeatureFrozenError as exc:
            raise ToolAuthorizationError(str(exc)) from exc

    def _require_host_session_state_management(self, host_authorized: bool) -> None:
        if not host_authorized:
            raise ToolAuthorizationError(
                "persistent memory and model-session state mutation are trusted-host operations"
            )
        try:
            self.freeze_policy.require_enabled("model.session_state.manage")
        except FeatureFrozenError as exc:
            raise ToolAuthorizationError(str(exc)) from exc

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        """Handle model-dispatched requests; external autonomous dispatch remains frozen."""
        return self._handle(request, host_authorized=False)

    def handle_host(self, request: dict[str, Any]) -> dict[str, Any]:
        """Handle an explicit trusted-host request with per-capability checks intact."""
        return self._handle(request, host_authorized=True)

    def _handle(self, request: dict[str, Any], *, host_authorized: bool) -> dict[str, Any]:
        if not isinstance(request, dict):
            raise TypeError("provider request must be an object")
        if not isinstance(host_authorized, bool):
            raise TypeError("host_authorized must be boolean")
        action = request.get("action")
        if action == "status":
            return {
                "provider_id": self.provider_id,
                "backend": "CPU",
                "route": "DC_MEMORY_LOGICAL",
                "turn_count": self.runtime.turn_count,
                "memory_runtime": self.runtime.inspect() if callable(getattr(self.runtime, "inspect", None)) else {
                    "provider_runtime": type(self.runtime).__name__
                },
                "model": self.runner.status(),
                "worker": {"running": False, "owner": "learning_job_manager"},
                "integration_contract": getattr(self, "integration_contract", None),
            }
        if action == "chat":
            image_payloads = request.get("images")
            if image_payloads is not None and not isinstance(self.runtime, DCM01MemoryRuntime):
                raise ToolAuthorizationError("this provider runtime does not support direct image input")
            respond_kwargs = {"observed_state": request.get("observed_state")}
            if image_payloads is not None:
                respond_kwargs["images"] = image_payloads
            report = self.runtime.respond(request.get("prompt", ""), **respond_kwargs)
            return {
                "answer": report["answer"],
                "provider_id": self.provider_id,
                "memory": report,
            }
        if action == "context_set":
            if not host_authorized:
                raise ToolAuthorizationError("runtime context configuration is a trusted-host operation")
            try:
                self.freeze_policy.require_enabled("runtime.context.configure")
            except FeatureFrozenError as exc:
                raise ToolAuthorizationError(str(exc)) from exc
            operation = getattr(self.runner, "set_context_size", None)
            if not callable(operation):
                raise ValueError("provider does not support runtime context reconfiguration")
            previous = getattr(self.runner, "context_size", None)
            report = operation(request.get("context_size"))
            if report.get("changed") and self.context_profile_path is not None:
                try:
                    profile = json.loads(self.context_profile_path.read_text(encoding="utf-8"))
                    runtime_options = profile.get("runtime")
                    if not isinstance(runtime_options, dict):
                        raise TypeError("model profile runtime section is invalid")
                    runtime_options["context_size"] = report["context_size"]
                    temporary = self.context_profile_path.with_suffix(self.context_profile_path.suffix + ".tmp")
                    temporary.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    temporary.replace(self.context_profile_path)
                except Exception as exc:
                    if isinstance(previous, int):
                        operation(previous)
                    raise RuntimeError("context changed at runtime but profile persistence failed; previous context restored") from exc
            return report
        if action == "tool_status":
            file_policy = self.file_tools.freeze_policy if self.file_tools is not None else None
            command_configured = bool(self.command_tools.allowed_commands)
            remote_policy = self.remote_tools.freeze_policy if self.remote_tools is not None else None
            in_process_tool_loop = getattr(self.runtime, "tool_calls_enabled", False)
            if not isinstance(in_process_tool_loop, bool):
                in_process_tool_loop = False
            in_process_tool_limit = getattr(self.runtime, "max_tool_calls", 0)
            if (isinstance(in_process_tool_limit, bool)
                    or not isinstance(in_process_tool_limit, int)
                    or in_process_tool_limit < 0):
                in_process_tool_limit = 0
            in_process_tool_loop_configured = in_process_tool_loop
            in_process_tool_loop = in_process_tool_loop and in_process_tool_limit > 0
            external_dispatch_enabled = not self.freeze_policy.is_frozen("agent.autonomous_tools")
            return {
                "file_tools": self.file_tools is not None,
                "file_read_enabled": file_policy is not None and not file_policy.is_frozen("tools.files.read"),
                "file_write_enabled": file_policy is not None and not file_policy.is_frozen("tools.files.write"),
                "file_delete_enabled": file_policy is not None and not file_policy.is_frozen("tools.files.delete"),
                "command_tools": command_configured,
                "command_tools_enabled": command_configured and not self.command_tools.freeze_policy.is_frozen("tools.command.execute"),
                "command_allowlist": sorted(self.command_tools.allowed_commands),
                "remote_tools": self.remote_tools is not None,
                "remote_tools_enabled": remote_policy is not None and not remote_policy.is_frozen("tools.remote.mcp"),
                "remote_capabilities": sorted(self.remote_tools.granted_capabilities)
                if self.remote_tools is not None else [],
                "autonomous_model_invocation": external_dispatch_enabled,
                "external_autonomous_tool_dispatch_enabled": external_dispatch_enabled,
                "in_process_tool_loop_configured": in_process_tool_loop_configured,
                "in_process_tool_loop_enabled": in_process_tool_loop,
                "in_process_tool_call_limit": in_process_tool_limit,
                "in_process_tool_loop_scope": "DCM01MemoryRuntime allowlist only",
                "host_file_read_available": file_policy is not None and not file_policy.is_frozen("tools.files.read"),
                "host_file_write_available": file_policy is not None and not file_policy.is_frozen("tools.files.write"),
                "host_file_delete_available": file_policy is not None and not file_policy.is_frozen("tools.files.delete"),
                "model_file_read_available": (
                    not self.freeze_policy.is_frozen("agent.autonomous_tools")
                    and file_policy is not None and not file_policy.is_frozen("tools.files.read")
                ),
            }
        if action in {"file_create", "file_read", "file_edit", "file_delete", "file_list", "command_run", "remote_call"} and not host_authorized:
            self._require_model_tool_dispatch()
        if action in {"file_create", "file_read", "file_edit", "file_delete", "file_list"}:
            if self.file_tools is None:
                raise ToolAuthorizationError("file tools are not configured for this provider")
            if action == "file_create":
                return self.file_tools.create_file(request.get("path"), request.get("content"))
            if action == "file_read":
                return self.file_tools.read_file(request.get("path"))
            if action == "file_edit":
                return self.file_tools.edit_file(
                    request.get("path"),
                    expected_sha256=request.get("expected_sha256"),
                    old_text=request.get("old_text"),
                    new_text=request.get("new_text"),
                )
            if action == "file_delete":
                return self.file_tools.delete_file(
                    request.get("path"), confirmed=request.get("confirmed", False)
                )
            return self.file_tools.list_files(request.get("path", "."))
        if action == "command_run":
            if self.command_tools is None:
                raise ToolAuthorizationError("command tools are disabled")
            return self.command_tools.run(
                request.get("name"), request.get("argv", ()),
                cwd=request.get("cwd"), timeout_seconds=request.get("timeout_seconds", 10),
            )
        if action == "remote_call":
            if self.remote_tools is None:
                raise ToolAuthorizationError("no authenticated MCP/Remote adapter is connected")
            return self.remote_tools.call(
                request.get("capability"), request.get("arguments", {}),
                request_id=request.get("request_id"),
            )
        if action == "web_search":
            from src.ai.native.lightweight_web_search import (
                LightweightWebSearch,
                WebAccessFrozen,
            )
            try:
                self.freeze_policy.require_enabled("web.search.readonly")
            except FeatureFrozenError as exc:
                raise WebAccessFrozen(str(exc)) from exc
            allowed = {"action", "query", "max_results"}
            unexpected = set(request) - allowed
            if unexpected:
                raise PermissionError(f"read-only search rejects non-query fields: {sorted(unexpected)}")
            search = self.web_search or LightweightWebSearch(freeze_policy=self.freeze_policy)
            return search.search(
                request.get("query", ""),
                wifi_capacity_bytes_per_second=512 * 1024,
                max_results=request.get("max_results", 5),
                operation="search", input_surface="search_query",
            )
        if action == "web_search_score":
            from src.ai.native.web_search_policy import WebSearchPolicy

            policy = WebSearchPolicy()
            return policy.evaluate(
                usefulness=request.get("usefulness"),
                work_product_units=request.get("work_product_units"),
                elapsed_seconds=request.get("elapsed_seconds"),
                downloaded_bytes=request.get("downloaded_bytes"),
                wifi_capacity_bytes_per_second=request.get("wifi_capacity_bytes_per_second"),
            )
        if action == "memory_list":
            operation = getattr(self.runtime, "memory_list", None)
            if not callable(operation):
                raise ValueError("provider does not expose direct logical memory management")
            return {"memory": operation()}
        if action == "memory_edit":
            self._require_host_session_state_management(host_authorized)
            operation = getattr(self.runtime, "memory_edit", None)
            if not callable(operation):
                raise ValueError("provider does not expose direct logical memory management")
            return operation(request.get("turn"), prompt=request.get("prompt"), answer=request.get("answer"))
        if action == "memory_forget":
            self._require_host_session_state_management(host_authorized)
            operation = getattr(self.runtime, "memory_forget", None)
            if not callable(operation):
                raise ValueError("provider does not expose direct logical memory management")
            return operation(request.get("turn"))
        if action in {"state_save", "state_restore", "state_find", "state_erase", "state_delete"}:
            self._require_host_session_state_management(host_authorized)
            if action == "state_save":
                return {"snapshot": self.runner.save_state(
                    request.get("name", "session"), slot_id=request.get("slot_id", 0),
                    context_fingerprint=request.get("context_fingerprint"),
                    session_id=request.get("session_id"),
                )}
            if action == "state_restore":
                return self.runner.restore_state(
                    request.get("name", "session"), slot_id=request.get("slot_id", 0),
                    context_fingerprint=request.get("context_fingerprint"),
                )
            if action == "state_find":
                return {"snapshot": self.runner.find_state(
                    context_fingerprint=request.get("context_fingerprint"),
                    slot_id=request.get("slot_id", 0), session_id=request.get("session_id"),
                )}
            if action == "state_erase":
                return self.runner.erase_slot(request.get("slot_id", 0))
            return self.runner.delete_state(request.get("name", "session"))
        raise ValueError(f"unsupported external provider action: {action}")

    def close(self) -> None:
        close = getattr(self.runtime.store, "close", None)
        if callable(close):
            close()
        self.runner.close()


def create_session(*, settings: dict[str, Any], root: str | Path) -> ExternalProviderSession:
    project = Path(root).resolve()
    provider_id = str(settings.get("provider_id", "smollm2-memory"))
    if provider_id == "qwen35-memory":
        from src.foundations.execution.sandbox_profile import (
            host_capacity,
            validate_sandbox_profile,
        )
        resource_profile_path = project / "configs" / "sandbox_profile.json"
        raw_resource_profile = json.loads(resource_profile_path.read_text(encoding="utf-8"))
        cpu_threads = int(validate_sandbox_profile(
            raw_resource_profile.get("profile", {}), host_capacity(project),
        )["profile"]["cpu_cores"])
        from src.foundations.execution.cpu_thread_budget import (
            configure_cpu_thread_budget,
            cpu_thread_environment,
        )
        configure_cpu_thread_budget(cpu_threads)
        os.environ.update(cpu_thread_environment(cpu_threads))
        profile_path = project / "configs" / "model_profiles" / "qwen35-memory.json"
        override = settings.get("qwen35_model_path") or os.environ.get("DC_M_QWEN35_MODEL")
        profile = load_model_profile(profile_path, model_path_override=override)
        runtime_options = profile.get("runtime", {})
        if not isinstance(runtime_options, dict):
            raise ValueError("Qwen runtime settings must be an object")
        requested_backend = str(runtime_options.get("backend", "CPU")).upper()
        runner = LlamaServerRunner(
            profile["model"]["path"],
            state_dir=project / "memory" / "external_states" / "qwen35-memory",
            log_path=project / "logs" / "llama_server_qwen35.log",
            context_size=int(runtime_options.get("context_size", 2048)),
            parallel_slots=int(runtime_options.get("parallel_slots", 1)),
            threads=min(int(runtime_options.get("threads", 2)), cpu_threads),
            request_timeout=float(runtime_options.get("request_timeout_seconds", 90)),
            reasoning_mode=profile["control"]["reasoning"],
            mmproj_path=runtime_options.get("mmproj_path"),
            mmproj_sha256=runtime_options.get("mmproj_sha256"),
            image_min_tokens=runtime_options.get("image_min_tokens"),
            load_mode=runtime_options.get("load_mode", "auto"),
            speculative_type=runtime_options.get("speculative_type", "none"),
            speculative_draft_max=runtime_options.get("speculative_draft_max", 3),
            backend=requested_backend,
        )
        from src.foundations.compute.executor import create_memory_executor
        from src.foundations.execution.resource_cost import (
            read_process_resource_snapshot,
        )
        memory_executor = None
        try:
            memory_executor, memory_executor_selection = create_memory_executor(
                profile["memory"].get("reasoning_executor", "CPU"),
            )
            runtime = DCM01MemoryRuntime(
                chat=runner.chat,
                memory_root=project / "memory" / "qwen35_memory_runtime",
                profile=profile,
                token_counter=runner.count_chat_tokens,
                history_cache=MarkdownHistoryCache(project / "memory" / "md_cache"),
                memory_executor=memory_executor,
                memory_executor_selection=memory_executor_selection,
                resource_observation_provider=lambda: read_process_resource_snapshot(
                    runner.process.pid if runner.process is not None else None,
                ),
            )
        except BaseException:
            close_executor = getattr(memory_executor, "close", None)
            if callable(close_executor):
                close_executor()
            runner.close()
            raise
        session = ExternalProviderSession(
            runner, runtime, provider_id,
            context_profile_path=profile_path,
            file_tools=FileToolSandbox(project / "workspace" / "agent"),
            command_tools=CommandToolRunner(allowed_commands={}),
            remote_tools=None,
        )
        session.integration_contract = ModelIntegrationContract(
            provider_id=provider_id,
            model_family="qwen35_hybrid_transformer",
            memory_route="dc_m_logical_memory_adapter",
            state_ownership="llama_cpp_opaque_recurrent_kv_state",
            training_route="teacher_text_intake_then_native_student_sft; qwen_finetune_unconnected",
            inference_backends=(f"llama_cpp_{runner.backend_actual.lower()}",),
            capabilities=(
                *DCM_SHARED_HOST_CAPABILITIES,
                "external_opaque_slot_state",
                "immutable_model_metadata",
                "direct_logical_memory_management",
                "web_http_access_frozen",
                "web_search_resource_reward",
                "variable_context_size",
                "bounded_file_tools",
                "command_tool_gateway_disabled_by_default",
                "remote_adapter_contract",
                *(("direct_multimodal_image_input",) if runtime_options.get("vision_enabled") else ()),
                *(("native_mtp_speculative_decoding",) if runtime_options.get("speculative_type") == "draft-mtp" else ()),
                *(("automatic_backend_selection",) if requested_backend == "AUTO" else ()),
            ),
        ).to_dict()
        return session

    inspection = model_inspect()
    if not inspection.get("model_found") or not inspection.get("runtime_found"):
        raise RuntimeError("External provider unavailable: configured GGUF model or llama.cpp runtime was not found.")
    model_path = inspection.get("model_path") or inspection.get("path")
    if not isinstance(model_path, str) or not model_path:
        raise RuntimeError("External model inspection did not expose its file path")
    runner = LlamaServerRunner(
        model_path,
        state_dir=project / "memory" / "external_states" / str(settings.get("provider_id", "smollm2-memory")),
        log_path=project / "logs" / "llama_server_external.log",
        context_size=int(os.environ.get("DC_M_LLAMA_CONTEXT", "512")),
        threads=int(os.environ.get("DC_M_LLAMA_THREADS", "4")),
    )
    try:
        runtime = SmolMemoryRuntime(
            infer=lambda prompt, **_kwargs: runner.infer(prompt, max_new_tokens=128),
            memory_root=project / "memory" / "smol_memory_runtime",
            model_id=str(inspection.get("sha256") or inspection.get("model_label") or "external-model"),
            backend="cpu",
            max_new_tokens=128,
            threads=4,
        )
    except BaseException:
        runner.close()
        raise
    return ExternalProviderSession(
        runner, runtime, str(settings.get("provider_id", "smollm2-memory")),
        file_tools=FileToolSandbox(project / "workspace" / "agent"),
        command_tools=CommandToolRunner(allowed_commands={}),
        remote_tools=None,
    )