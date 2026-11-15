"""CLI bridge for the DC-M Node frontend."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adaptive_core import (
    AdaptiveMemory,
    KVStateCache,
    ModelSelfAccess,
)
from src.canonical_weights import CanonicalWeightStore
from src.capability_routing import (
    BackendCapabilityRegistry,
    BackendRewardRouter,
    make_route_profile_id,
)
from src.context_value_policy import ContextValuePolicy
from src.foundations.evaluation.model_evaluator import evaluate_model_candidate
from src.foundations.learning.memory import ContextMemoryRegion, FeedbackHistoryStore
from src.learning_runtime import (
    ContextFeedbackSession,
    append_context_from_checkpoint,
    sanitize_legacy_result_memory,
)
from src.memory_reallocation import MemoryReallocationController
from src.reward import apply_success_latency_decay
from src.runtime_backends import RuntimeSettings, detect_backends, resolve_backend
from src.runtime_extensions import (
    agent_action_command,
    media_command,
    state_response_command,
)
from src.runtime_extensions import route_command as route_extension_command
from src.self_improvement import SelfTuningConfig
from src.self_reflection import (
    SelfReflectionController,
    resource_status,
    safe_calculate,
)


def detect() -> dict[str, str]:
    return detect_backends(run_compute_probe=True)


def session(name: str) -> None:
    settings = RuntimeSettings().load()
    status = detect()
    resolution = resolve_backend(name, status, bool(settings.get("user_selected_backend")))
    memory_first = bool(settings.get("memory_first", True))
    print(json.dumps({
        "status": status,
        "resolution": resolution,
        "memory_first_enabled": memory_first,
        "inference_route": "DC_MEMORY" if memory_first else "MODEL_NATIVE",
        "memory_executor": settings.get("memory_executor", "AUTO"),
    }, ensure_ascii=False))


def health(backend: str, seconds: int = 5) -> None:
    """Check the explicitly configured standard or DC memory-mediated inference route."""
    import torch

    from src.ai.native.model import SEP_ID, CharTokenizer, TinyCharGRU
    from src.foundations.memory.workspace import MemoryWorkspace

    settings = RuntimeSettings().load()
    tuning = SelfTuningConfig(ROOT / "configs" / "self_tuning.json").load()
    model_id = settings.get("model_id", "tiny-char-gru")
    test_profile = settings.get("test_model_id", "standard")
    memory_first = bool(settings.get("memory_first", True))
    if model_id != "tiny-char-gru":
        raise ValueError(f"Model checkpoint is not installed: {model_id}")
    if test_profile not in {"standard", "numeric-smoke"}:
        raise ValueError(f"Unsupported test profile: {test_profile}")
    checkpoint_path = ROOT / "checkpoints" / "dc_m01_tiny.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
    model = TinyCharGRU(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    torch.set_num_threads(1)
    canonical_store = CanonicalWeightStore(model, model_id=model_id)
    auto_route_requested = str(backend).upper() == "AUTO"
    auto_route_detail = None
    if auto_route_requested:
        detected_status = detect_backends(run_compute_probe=True)
        capability_registry = BackendCapabilityRegistry()
        available_routes = capability_registry.available_backends("model_inference", detected_status)
        router = BackendRewardRouter(ROOT / "memory" / "backend_route_rewards.json",
                                     ROOT / "memory" / "backend_route_actions.jsonl")
        profile_prompt = "数値 12 に対して応答せよ。" if test_profile == "numeric-smoke" else "数値 7 に対して応答せよ。"
        profile_id = make_route_profile_id(canonical_store.snapshot().fingerprint, "model_inference",
                                           input_tokens=len(tokenizer.encode(profile_prompt)), max_new_tokens=24)
        calibration_report = None
        if any(router.needs_measurement("model_inference", name, profile_id) for name in available_routes):
            # Calibrate new workload/model profiles once before auto-selecting a route.
            # Include CPU whenever available so parity has a trusted reference.
            from src.capability_routing import RouteBenchmark
            benchmark_cache = KVStateCache(capacity=32)
            executors = {}
            prompts = ["数値 7 に対して応答せよ。", "数値 12 に対して応答せよ。", "数値 99 に対して応答せよ。"]
            if "CPU" in available_routes:
                executors["CPU"] = lambda item: model.generate_cached(
                    item, tokenizer, max_new_tokens=24, state_cache=benchmark_cache)
            if "GPU" in available_routes:
                from src.vulkan_gru_backend import generate as vulkan_generate
                executors["GPU"] = lambda item: vulkan_generate(
                    item, max_new_tokens=24, canonical_store=canonical_store, tokenizer=tokenizer)[0]
            calibration_report = RouteBenchmark(router).run(
                executors, prompts=prompts, repeats=1,
                task_family="model_inference", profile_id=profile_id)
            report_path = ROOT / "build" / "backend_route_benchmark.json"
            report_path.write_text(json.dumps(calibration_report, ensure_ascii=False, indent=2, allow_nan=False) + chr(10),
                                    encoding="utf-8")
            calibration_report["report_path"] = str(report_path)
        selected_backend = router.choose("model_inference", available_routes, profile_id=profile_id)
        auto_route_detail = {"selected_backend": selected_backend, "available_backends": available_routes,
                             "profile_id": profile_id, "status": detected_status,
                             "calibration_performed": calibration_report is not None,
                             "calibration": calibration_report,
                             "reward_table": router.describe("model_inference", available_routes, profile_id)}
        backend = selected_backend

    prompt = "数値 12 に対して応答せよ。" if test_profile == "numeric-smoke" else "数値 7 に対して応答せよ。"
    expected_answer = "12" if test_profile == "numeric-smoke" else "7"
    learning_session = ContextFeedbackSession(
        ROOT / "memory", prompt=prompt, model=model, tokenizer=tokenizer,
        metadata={"source": "health_test", "test_profile": test_profile, "task_family": "numeric_answer"},
    )
    adaptive_memory_path = ROOT / "memory" / "adaptive_memory.json"
    adaptive_memory = AdaptiveMemory.load(adaptive_memory_path, capacity=tuning["memory_active_capacity"], archive_capacity=tuning["memory_archive_capacity"])
    migrated_legacy_records = sanitize_legacy_result_memory(
        adaptive_memory, adaptive_memory_path, ROOT / "memory" / "private_learning"
    )
    adaptive_memory.reconfigure_capacity(capacity=tuning["memory_active_capacity"], archive_capacity=tuning["memory_archive_capacity"], now=time.time())
    state_cache = KVStateCache(capacity=tuning["state_cache_capacity"])
    self_access = ModelSelfAccess(model, adaptive_memory, state_cache, canonical_store=canonical_store)
    body_summary = self_access.inspect_body()
    if adaptive_memory.read("runtime:consecutive_failures") is None:
        adaptive_memory.write("runtime:consecutive_failures", 0, importance=0.7, timestamp=time.time())
    previous_failure_count = int(adaptive_memory.read("runtime:consecutive_failures") or 0)
    with torch.inference_mode():
        prefix_ids = tokenizer.encode(prompt) + [SEP_ID]
        prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long)
        first_logits = model(prefix_tensor)[0, -1, :]
        probabilities = torch.softmax(first_logits, dim=-1)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum()
        uncertainty = float((entropy / torch.log(torch.tensor(float(max(tokenizer.vocab_size, 2))))).clamp(0, 1).item())
    reflection_controller = SelfReflectionController(ROOT / "memory" / "self_reflection_actions.jsonl")
    preliminary_resources = resource_status(memory_used_bytes=0, memory_budget_bytes=65_536)
    if settings.get("reasoning_mode", "adaptive") == "adaptive":
        reasoning_decision = reflection_controller.choose_reasoning(
            uncertainty=uncertainty,
            recent_failures=previous_failure_count,
            available_memory_percent=preliminary_resources["ram_available_percent"],
        )
    else:
        reasoning_decision = {"reasoning_on": False, "reason": "direct_mode_forced",
                              "uncertainty": uncertainty, "recent_failures": previous_failure_count,
                              "extra_token_budget": 0, "mode": "direct_inference"}
    reasoning_decision["executor"] = "tool_verified_self_reflection_for_supported_arithmetic_tasks"
    reasoning_decision["current_health_task_executor"] = "not_applicable_to_plain_numeric_prompt"
    adaptive_memory.write("runtime:reasoning_policy", reasoning_decision, importance=0.65,
                          reward=0.0, timestamp=time.time())
    workspace = None
    reallocation_controller = None
    context_decision = None
    routed_prompt = prompt
    if memory_first:
        layout = "task_packed" if settings.get("memory_layout", "task_packed") == "task_packed" else "default"
        workspace = MemoryWorkspace(layout_name=layout)
        workspace.write("prompt", prompt)
        workspace.write("context", {
            "model_id": model_id,
            "test_profile": test_profile,
            "configured_backend": settings["configured_backend"],
            "inference_route": "DC_MEMORY",
        })
        reallocation_controller = MemoryReallocationController(
            workspace, ROOT / "memory" / "reallocation_actions.jsonl"
        )
        if settings.get("context_reallocation_enabled", True):
            context_policy = ContextValuePolicy(ROOT / "memory" / "private_learning")
            context_decision = reallocation_controller.select_context(
                context_policy,
                learning_session.region,
                "numeric_answer",
                prompt,
                immediate_penalty=float(learning_session.read_result.get("access_penalty", 0.0005)),
                difficulty=uncertainty,
                current_record_id=learning_session.handle["id"],
                allow_high_difficulty_exploration=bool(settings.get("context_exploration_enabled", False)),
                max_context_records=2,
            )
            if context_decision["context_selected_count"]:
                routed_prompt = context_decision["composed_prompt"]
                workspace.write("prompt", routed_prompt)
                workspace.write("context", {
                    "model_id": model_id,
                    "test_profile": test_profile,
                    "inference_route": "DC_MEMORY",
                    "context_record_ids": context_decision["context_record_ids"],
                    "selection_mode": context_decision["mode"],
                })

    def active_prompt() -> str:
        if workspace is not None:
            value = workspace.read("prompt")
            if not isinstance(value, str):
                raise RuntimeError("DC memory route lost its prompt")
            return value
        return prompt

    def build_inference(selected_backend: str):
        if selected_backend in {"GPU", "DC_GPU"}:
            from src.vulkan_gru_backend import generate as vulkan_generate
            def run_canonical_gpu():
                answer, sync_details = vulkan_generate(active_prompt(), max_new_tokens=24,
                                                       canonical_store=canonical_store, tokenizer=tokenizer)
                return answer, {
                    "device": "Vulkan", "status": "OK", "compute": "Vulkan_GRU",
                    "route": "DC_MEMORY+Vulkan" if workspace is not None else "MODEL_NATIVE+Vulkan",
                    "canonical_revision": sync_details.get("canonical_revision", "unknown"),
                    "canonical_fingerprint": sync_details.get("canonical_fingerprint", "unknown"),
                    "weight_source": sync_details.get("weight_source", "canonical_cpu_ram"),
                }
            return run_canonical_gpu
        if workspace is not None:
            return lambda: (
                model.generate_cached(active_prompt(), tokenizer, max_new_tokens=24, state_cache=state_cache),
                {"device": "CPU", "status": "OK", "compute": "CPU_GRU_cached_prefix_state", "route": "DC_MEMORY"},
            )
        return lambda: (
            model.generate(prompt, tokenizer, max_new_tokens=24),
            {"device": "CPU", "status": "OK", "compute": "CPU_GRU_full_prefix", "route": "MODEL_NATIVE"},
        )

    inference = build_inference(backend)
    started = time.perf_counter()
    deadline = started + max(1, min(seconds, 10))
    runs = 0
    exact_answer_runs = 0
    failed_attempts = 0
    last_answer = ""
    last_inference_ms = 0.0
    error = None
    with torch.inference_mode():
        while runs == 0 or time.perf_counter() < deadline:
            try:
                inference_started = time.perf_counter()
                last_answer, details = inference()
                last_inference_ms = (time.perf_counter() - inference_started) * 1000.0
                if workspace is not None:
                    workspace.write("answer", last_answer)
                    if workspace.read("answer") != last_answer:
                        raise RuntimeError("DC memory workspace answer readback mismatch")
                inference_details = details
                runs += 1
                if last_answer.strip() == expected_answer:
                    exact_answer_runs += 1
            except Exception as exc:
                failed_attempts += 1
                error = f"{type(exc).__name__}: {exc}"
                if backend in {"GPU", "DC_GPU"}:
                    backend = "DC_CPU" if workspace is not None else "CPU"
                    inference = build_inference(backend)
                    continue
                raise
            finally:
                if workspace is not None and (runs == 0 or runs % tuning["context_prune_every_n_turns"] == 0):
                    workspace.reset_scratch()
                    workspace.write("prompt", routed_prompt)
                    workspace.write("context", {
                        "model_id": model_id,
                        "test_profile": test_profile,
                        "inference_route": "DC_MEMORY",
                        "context_record_ids": context_decision["context_record_ids"] if context_decision else [],
                    })

    elapsed = time.perf_counter() - started
    route = "DC_MEMORY" if workspace is not None else "MODEL_NATIVE"
    compute_name = inference_details.get("compute", "unknown")
    exact_answer = last_answer.strip() == expected_answer
    quality_reward = float(evaluate_model_candidate(last_answer, expected_answer)["total_reward"])
    latency_reward = apply_success_latency_decay(quality_reward, elapsed_ms=last_inference_ms)
    raw_reward = float(latency_reward["adjusted_reward"])
    normalized_outcome = max(-1.0, min(1.0, raw_reward / 1.1))
    feedback_result = learning_session.finish(
        task_score=normalized_outcome,
        details={
            "expected": expected_answer,
            "predicted": last_answer,
            "exact_match": exact_answer,
            "evaluation_channel": "model_candidate",
        },
    )
    context_comparison = None
    if context_decision and context_decision["context_selected_count"] and backend in {"CPU", "DC_CPU"}:
        # Paired evaluation is only used on CPU so the context variable is not
        # confounded with a different compute backend.
        baseline_answer = model.generate_cached(prompt, tokenizer, max_new_tokens=24, state_cache=state_cache)
        baseline_score = max(-1.0, min(1.0, float(evaluate_model_candidate(baseline_answer, expected_answer)["total_reward"]) / 1.1))
        context_score = max(-1.0, min(1.0, quality_reward / 1.1))
        context_comparison = ContextValuePolicy(ROOT / "memory" / "private_learning").observe_comparison(
            "numeric_answer", score_without_context=baseline_score,
            score_with_context=context_score, difficulty=uncertainty,
        )
    promoted_context = None
    if exact_answer:
        promoted_context = learning_session.region.append(
            f"検証済み依頼: {prompt}\n検証済み回答: {last_answer}",
            model=model,
            tokenizer=tokenizer,
            metadata={"source": "verified_runtime_result", "task_family": "numeric_answer", "exact_match": True},
        )
    previous_failures = int(adaptive_memory.read("runtime:consecutive_failures") or 0)
    consecutive_failures = 0 if exact_answer else min(1000, previous_failures + 1)
    visible_level = float(feedback_result["display_level"])
    # Keep fine-grained answer/reward details in the private learning vault only.
    # General AdaptiveMemory receives the same ordinal signal the model-facing
    # history API exposes, never the failed answer or raw score.
    adaptive_memory.write("runtime:consecutive_failures", consecutive_failures, importance=0.7,
                          reward=visible_level, work_units=runs, timestamp=time.time())
    adaptive_memory.write(
        f"result:{time.time_ns()}",
        {"task_profile": test_profile, "feedback_level": visible_level,
         "output_latency_ms": round(last_inference_ms, 3),
         "session_elapsed_ms": round(elapsed * 1000.0, 3),
         "backend": backend, "route": route},
        importance=1.0 if exact_answer else 0.45, reward=visible_level,
        work_units=runs, timestamp=time.time(),
    )
    adaptive_memory.save(adaptive_memory_path)
    print(
        f"health_test=OK execution=PASS backend={backend} compute={compute_name} "
        f"device={inference_details.get('device', 'CPU')} "
        f"runs={runs} failed_attempts={failed_attempts} elapsed_s={elapsed:.3f} "
        f"expected_answer={expected_answer!r} last_answer={last_answer!r} "
        f"exact_answer={'PASS' if exact_answer else 'FAIL'} "
        f"model_id={model_id} test_profile={test_profile} "
        f"route={route} memory_layout={workspace.layout_name if workspace else 'not_used'} "
        f"reset_count={workspace.reset_count if workspace else 0}"
    )
    print(f"successful_inference_runs={runs}; required_successes=1; passed={runs >= 1}")
    print(f"推論実行目標回数 / 実行成功回数: 1 / {runs}; execution={'PASS' if runs >= 1 else 'FAIL'}")
    print(f"成功目標回数 / 成功回数（回答完全一致）: {runs} / {exact_answer_runs}")
    print(f"回答正解判定（最終出力）: expected={expected_answer!r}; actual={last_answer!r}; exact_match={'PASS' if exact_answer else 'FAIL'}")
    print(f"検査結果: 実行経路={'PASS' if runs >= 1 else 'FAIL'}; 回答正解={'PASS' if exact_answer else 'FAIL'}; backend={backend}; route={route}; compute={compute_name}")
    print(f"adaptive_memory=active:{adaptive_memory.size},compressed:{adaptive_memory.archive_size},kv_prefix_cache_entries:{state_cache.size}")
    print("canonical_weight_source=" + json.dumps(canonical_store.inspect(), ensure_ascii=False, separators=(",", ":")))
    if auto_route_detail is not None:
        print("adaptive_route=" + json.dumps(auto_route_detail, ensure_ascii=False, separators=(",", ":")))
        print("adaptive_route_note=route choice is a persisted measured runtime policy; TinyCharGRU does not emit actions itself")
    if context_decision is not None:
        print(
            "memory_reallocation="
            f"enabled:{bool(settings.get('context_reallocation_enabled', True))},"
            f"selected:{context_decision['context_selected_count']},"
            f"mode:{context_decision['mode']},"
            f"feedback_level:{context_decision['feedback_level']:+.1f},"
            f"layout:{workspace.layout_name if workspace else 'not_used'},"
            f"controller=active,model_action_decoder=not_connected"
        )
        if context_comparison is not None:
            print(f"context_ab_comparison={json.dumps(context_comparison, ensure_ascii=False)}")
        if promoted_context is not None:
            print(f"verified_context_promoted={promoted_context['id']}")
        print(f"memory_action_audit={ROOT / 'memory' / 'reallocation_actions.jsonl'}")
    print(f"legacy_feedback_privacy_migration={migrated_legacy_records}")
    context_summary = learning_session.summary()
    print(f"context_memory=records:{context_summary['records']},capacity:{context_summary['capacity']},precision:{context_summary.get('memory_precision')},context_bytes:{context_summary['context_bytes']},access_penalty:{context_summary['access_penalty']:.6f},feedback_level:{feedback_result['display_level']:+.1f}")
    print(f"model_self_access=available,parameter_tensors:{body_summary['parameter_count']},bounded_parameter_edit_api=available")
    print(f"reward_latency_efficiency=quality_reward:{quality_reward:.6f},adjusted_reward:{raw_reward:.6f},latency_multiplier:{latency_reward['latency_multiplier']:.6f},output_latency_ms:{last_inference_ms:.3f},curve:piecewise_linear_10s_30s_1m_10m_20m_40m_60m,floor_at_1h:0.2,failures_unchanged:true")
    import json as _json
    working_bytes = len(_json.dumps({"adaptive": adaptive_memory.retrieve(top_k=tuning["memory_active_capacity"]),
                                      "context": learning_session.region.list_summary()}, ensure_ascii=False).encode("utf-8"))
    resource_snapshot = resource_status(memory_used_bytes=working_bytes, memory_budget_bytes=65_536)
    print(f"adaptive_reasoning_switch=decision:{'ON' if reasoning_decision['reasoning_on'] else 'OFF'},mode:{reasoning_decision.get('mode', 'direct_inference')},reason:{reasoning_decision['reason']},uncertainty:{reasoning_decision['uncertainty']:.4f},failures:{reasoning_decision['recent_failures']},executor={reasoning_decision['executor']},health_executor={reasoning_decision['current_health_task_executor']}")
    print("reasoning_note=adaptive switch is active; TinyCharGRU does not generate tool calls itself, so supported arithmetic tasks use the explicit controller/tool executor")
    print("resource_status=" + _json.dumps(resource_snapshot, ensure_ascii=False, separators=(",", ":")))
    if error:
        print(f"gpu_fallback_warning={error}")
    if workspace is not None:
        print("memory_owner=DC MemoryWorkspace (prompt, answer and context read/write checked through logical slots)")
        print("memory_note=logical workspace routing; this does not claim physical OS RAM or PyTorch tensors are relocated")
    else:
        print("memory_owner=MODEL_NATIVE (DC MemoryWorkspace bypassed; standard full-prefix CPU generation is used)")
    print("language_model=experimental character-level GRU; UI language is configured independently")
    if backend in {"NPU", "DC_NPU"}:
        print("npu_model_inference=WARNING (no supported NPU runtime detected)")


def md_cache_command(action: str, args: list[str]) -> None:
    import json

    from src.markdown_history_cache import MarkdownHistoryCache
    cache = MarkdownHistoryCache(ROOT / "memory" / "md_cache")
    if action == "list":
        print(json.dumps({"retention_days": cache.retention_days,
                          "entries": cache.list_entries()}, ensure_ascii=False, indent=2))
    elif action == "retention" and len(args) == 1:
        value = None if args[0].lower() in {"unlimited", "none", "無期限"} else int(args[0])
        print(json.dumps(cache.configure_retention(value), ensure_ascii=False))
    elif action == "put" and len(args) >= 3:
        key, version, markdown_path = args[:3]
        complete = "--complete" in args[3:]
        importance = 1.0
        if "--importance" in args[3:]:
            index = args.index("--importance", 3)
            importance = float(args[index + 1])
        markdown = Path(markdown_path).read_text(encoding="utf-8")
        result = cache.store_artifact(key, version, markdown, complete=complete,
                                      importance=importance)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif action == "show" and len(args) == 1 and "@" in args[0]:
        key, version = args[0].rsplit("@", 1)
        result = cache.read_artifact(key, version)
        if result is None:
            raise SystemExit("artifact version not found")
        print(result["markdown"], end="")
    elif action == "consolidate" and len(args) == 1:
        result = cache.auto_consolidate() if args[0] == "auto" else cache.consolidate(args[0])
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif action == "recent":
        print(json.dumps(cache.recent_sessions(limit=int(args[0]) if args else 8),
                         ensure_ascii=False, indent=2))
    else:
        raise SystemExit("usage: md-cache list | retention 30|unlimited | put KEY VERSION FILE [--complete] [--importance 0..1] | show KEY@VERSION | consolidate initial|middle|late|auto | recent [COUNT]")


def memory_command(action: str, args: list[str]) -> None:
    """Inspect and safely mutate the same persisted self-memory used by runtime."""
    import json
    path = ROOT / "memory" / "adaptive_memory.json"
    memory = AdaptiveMemory.load(path, capacity=64, archive_capacity=256)
    sanitize_legacy_result_memory(memory, path, ROOT / "memory" / "private_learning")
    if action == "inspect":
        if not args:
            print(json.dumps({"active": memory.size, "compressed": memory.archive_size}, ensure_ascii=False))
        else:
            print(json.dumps(memory.inspect(args[0]), ensure_ascii=False))
    elif action == "retrieve":
        top_k = max(1, min(20, int(args[0]) if args else 5))
        print(json.dumps(memory.retrieve(top_k=top_k), ensure_ascii=False))
    elif action == "write" and len(args) >= 2:
        value = json.loads(" ".join(args[1:]))
        if memory.inspect(args[0]) is None:
            memory.write(args[0], value, importance=0.5, timestamp=time.time())
        else:
            memory.mutate(args[0], value, timestamp=time.time())
        memory.save(path)
        print(json.dumps({"written": args[0]}, ensure_ascii=False))
    elif action == "compress" and args:
        changed = memory.compress(args[0])
        memory.save(path)
        print(json.dumps({"compressed": args[0], "changed": changed}, ensure_ascii=False))
    elif action == "restore" and args:
        changed = memory.restore(args[0], timestamp=time.time())
        memory.save(path)
        print(json.dumps({"restored": args[0], "changed": changed}, ensure_ascii=False))
    elif action == "consolidate" and len(args) == 1:
        result = memory.consolidate(stage=args[0])
        memory.save(path)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        raise SystemExit("usage: memory inspect [KEY] | retrieve [TOP_K] | write KEY JSON | compress KEY | restore KEY | consolidate initial|middle|late")


def context_command(action: str, args: list[str]) -> None:
    region = ContextMemoryRegion(ROOT / "memory" / "context_region", capacity="auto")
    if action == "list":
        print(json.dumps(region.list_summary(), ensure_ascii=False, indent=2))
    elif action == "append" and args:
        task_family = "general"
        text_args = args
        if len(args) >= 3 and args[0] == "--family":
            task_family = args[1]
            text_args = args[2:]
        result = append_context_from_checkpoint(
            ROOT / "memory", ROOT / "checkpoints" / "dc_m01_tiny.pt",
            " ".join(text_args), task_family=task_family,
        )
        print(json.dumps(result, ensure_ascii=False))
    elif action == "read" and args:
        result = region.read(args[0])
        if result is None:
            raise SystemExit("context record not found")
        # The read command is a user/debug tool; model-visible history remains the
        # public quantized feedback API and does not automatically include raw text.
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        raise SystemExit("usage: runtime_cli.py context list | append TEXT | read ID")


def feedback_command(action: str, args: list[str]) -> None:
    if action != "show":
        raise SystemExit("usage: runtime_cli.py feedback show [LIMIT]")
    limit = max(0, min(100, int(args[0]) if args else 20))
    store = FeedbackHistoryStore(ROOT / "memory" / "private_learning")
    print(json.dumps(store.public_history(limit), ensure_ascii=False, indent=2))



def context_policy_command(action: str, args: list[str]) -> None:
    policy = ContextValuePolicy(ROOT / "memory" / "private_learning")
    if action == "summary":
        print(json.dumps(policy.public_summary(), ensure_ascii=False, indent=2))
    elif action == "decide" and len(args) >= 2:
        result = policy.decide(
            args[0],
            immediate_penalty=float(args[1]),
            difficulty=float(args[2]) if len(args) > 2 else 0.0,
            expected_reuse_value=float(args[3]) if len(args) > 3 else 0.0,
            allow_high_difficulty_exploration=(len(args) > 4 and args[4].lower() in {"1", "true", "yes"}),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif action == "observe" and len(args) >= 3:
        result = policy.observe_comparison(
            args[0],
            score_without_context=float(args[1]),
            score_with_context=float(args[2]),
            difficulty=float(args[3]) if len(args) > 3 else 0.0,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif action == "select" and len(args) >= 3:
        family, penalty = args[0], float(args[1])
        difficulty, reuse, explore = 0.0, 0.0, False
        prompt_args = []
        for item in args[2:]:
            if item.startswith("--difficulty="):
                difficulty = float(item.split("=", 1)[1])
            elif item.startswith("--reuse="):
                reuse = float(item.split("=", 1)[1])
            elif item == "--explore":
                explore = True
            else:
                prompt_args.append(item)
        result = policy.select_context(
            ContextMemoryRegion(ROOT / "memory" / "context_region", capacity="auto"),
            family, " ".join(prompt_args),
            immediate_penalty=penalty, difficulty=difficulty,
            expected_reuse_value=reuse,
            allow_high_difficulty_exploration=explore,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        raise SystemExit(
            "usage: runtime_cli.py context-policy summary | "
            "decide FAMILY PENALTY [DIFFICULTY] [REUSE_VALUE] [EXPLORE] | "
            "observe FAMILY SCORE_WITHOUT SCORE_WITH [DIFFICULTY] | "
            "select FAMILY PENALTY [--difficulty=N] [--reuse=N] [--explore] PROMPT..."
        )



def self_reflection_command(action: str, args: list[str]) -> None:
    controller = SelfReflectionController(ROOT / "memory" / "self_reflection_actions.jsonl")
    if action == "status":
        print(json.dumps(controller.status(), ensure_ascii=False, indent=2))
    elif action == "solve" and args:
        expression = args[0]
        candidate = args[1] if len(args) > 1 else ""
        resources = resource_status(memory_budget_bytes=65_536)
        expected_value = safe_calculate(expression)
        expected = str(int(expected_value)) if isinstance(expected_value, float) and expected_value.is_integer() else str(expected_value)
        candidate_is_wrong = bool(candidate) and candidate.strip() != expected
        decision = controller.choose_reasoning(
            uncertainty=0.9 if not candidate or candidate_is_wrong else 0.1,
            recent_failures=2 if candidate_is_wrong else 0,
            available_memory_percent=resources["ram_available_percent"],
        )
        adaptive = RuntimeSettings().load().get("reasoning_mode", "adaptive") == "adaptive"
        allow_tools = adaptive and bool(decision["reasoning_on"])
        result = controller.solve_numeric(expression, model_answer=candidate, allow_tools=allow_tools)
        result["configured_reasoning_mode"] = "adaptive" if adaptive else "direct"
        result["tool_execution_allowed"] = allow_tools
        result["reasoning_decision"] = decision
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif action == "benchmark":
        import subprocess
        completed = subprocess.run(
            [sys.executable, "-m", "src.concept_benchmark", "--repeats", "2"],
            cwd=ROOT, check=False, text=True,
        )
        if completed.returncode:
            raise SystemExit(completed.returncode)
    else:
        raise SystemExit("usage: runtime_cli.py self-reflection status | solve EXPRESSION [MODEL_ANSWER] | benchmark")


def smol_memory_command(args: list[str]) -> None:
    """Run the real SmolLM2 model through DC-M01's persisted memory bridge."""
    if not args:
        raise SystemExit("usage: smol-memory PROMPT [--state JSON_OBJECT]")
    prompt = args[0]
    observed_state = None
    if len(args) > 1:
        if len(args) != 3 or args[1] != "--state":
            raise SystemExit("usage: smol-memory PROMPT [--state JSON_OBJECT]")
        try:
            observed_state = json.loads(args[2])
        except json.JSONDecodeError as exc:
            raise SystemExit("--state must be a JSON object") from exc
        if not isinstance(observed_state, dict):
            raise SystemExit("--state must be a JSON object")
    from src.ai.external.llama_inference import infer, model_inspect
    from src.ai.external.memory_runtime import SmolMemoryRuntime

    inspection = model_inspect()
    if not inspection.get("model_found") or not inspection.get("runtime_found"):
        raise SystemExit("SmolLM2 GGUF or llama-cli is unavailable; check model_inspect")
    if observed_state is None:
        settings = RuntimeSettings().load()
        observed_state = {
            "runtime": {
                "platform": __import__("platform").platform(),
                "python": __import__("platform").python_version(),
                "configured_backend": settings.get("configured_backend", "CPU"),
                "actual_backend_for_this_route": "cpu",
                "memory_first": bool(settings.get("memory_first", True)),
            },
            "model": {key: inspection.get(key) for key in (
                "model_label", "model_path", "model_bytes", "sha256", "runtime_kind",
            )},
            "capabilities": {
                "logical_memory_graph": True,
                "persistent_turn_history": True,
                "gpu_offload_verified": False,
                "npu_executor_integrated": False,
            },
        }
    runtime = SmolMemoryRuntime(
        infer=infer,
        memory_root=ROOT / "memory" / "smol_memory_runtime",
        model_id="smollm2-360m-instruct-iq4_nl",
        backend="cpu",
        max_new_tokens=128,
        threads=4,
    )
    report = runtime.respond(prompt, observed_state=observed_state)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def tool_command(action: str, args: list[str]) -> None:
    from src.tool_learning import tool_cli_command
    tool_cli_command(action, args, ROOT)


def memory_view_command(action: str, args: list[str]) -> None:
    from src.tool_learning import memory_view_cli_command
    memory_view_cli_command(action, args, ROOT)


def self_tuning_command(action: str, args: list[str]) -> None:
    config = SelfTuningConfig(ROOT / "configs" / "self_tuning.json")
    if action == "show":
        print(json.dumps(config.load(), ensure_ascii=False, indent=2, sort_keys=True))
    elif action == "set" and len(args) == 2:
        try:
            value = int(args[1])
        except ValueError as exc:
            raise SystemExit("setting value must be an integer") from exc
        print(json.dumps(config.update({args[0]: value}), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        raise SystemExit("usage: runtime_cli.py self-tuning show | self-tuning set KEY INTEGER")


def forecast_comparison_command(args: list[str]) -> None:
    import json

    from src.forecast_visualizer import write_forecast_comparison_svg
    if not args:
        raise SystemExit("usage: forecast-compare COMPARISON.json [--svg OUT.svg]")
    source = Path(args[0])
    destination = source.with_suffix(".svg")
    if "--svg" in args[1:]:
        index = args.index("--svg", 1)
        if index + 1 >= len(args):
            raise SystemExit("--svg requires an output path")
        destination = Path(args[index + 1])
    comparison = json.loads(source.read_text(encoding="utf-8"))
    output = write_forecast_comparison_svg(comparison, destination)
    print(json.dumps({"svg": str(output), "scenario_count": len(comparison.get("balance_curves", {}))},
                     ensure_ascii=False))

def virtual_forecast_command(args: list[str]) -> None:
    """Run a read-only forecast and optional external curve export."""
    from src.virtual_forecast import main as forecast_main
    if len(args) == 1 and args[0].lstrip().startswith("["):
        forecast_args = ["--scenario", args[0]]
    else:
        forecast_args = list(args)
    original_argv = sys.argv
    try:
        sys.argv = ["virtual_forecast", *forecast_args]
        forecast_main()
    finally:
        sys.argv = original_argv



def provider_registry_command(action: str, args: list[str]) -> None:
    from src.core_runtime.providers import builtin_registry, trust_provider
    if action == "trust" and len(args) == 1:
        result = trust_provider(args[0], ROOT)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    registry = builtin_registry(ROOT)
    if action in {"list", "json", ""}:
        print(json.dumps(registry.list(), ensure_ascii=False, indent=2))
    elif action == "show" and len(args) == 1:
        print(json.dumps(registry.get(args[0]).to_dict(), ensure_ascii=False, indent=2))
    elif action == "select" and len(args) == 1:
        provider = registry.resolve(args[0], "chat")
        lock_path = ROOT / "runtime" / "agent.lock"
        if lock_path.exists():
            try:
                pid = int(lock_path.read_text(encoding="ascii").strip())
            except ValueError:
                pid = None
            if pid is not None:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pass
                except PermissionError as exc:
                    raise SystemExit("Cannot verify service PID; stop the active service before selecting a provider.") from exc
                else:
                    raise SystemExit("Stop the active DC-M service before selecting a provider.")
        RuntimeSettings().update({"provider_id": provider.id})
        print(json.dumps({"selected_provider": provider.id, "title": provider.title,
                          "status": provider.status, "saved": True,
                          "runtime_restart_required": True}, ensure_ascii=False, indent=2))
    else:
        raise SystemExit("usage: provider-registry list|show ID|trust ID|select ID")


def teacher_data_command(action: str, args: list[str]) -> None:
    from src.ai.native.teacher_data import TeacherDataset
    dataset = TeacherDataset(ROOT / "data" / "teacher_candidates.jsonl")
    if action == "list":
        print(json.dumps(dataset.list(), ensure_ascii=False, indent=2))
    elif action == "ingest" and len(args) == 1:
        try:
            payload = json.loads(args[0])
        except json.JSONDecodeError as exc:
            raise SystemExit("ingest argument must be JSON") from exc
        if not isinstance(payload, dict):
            raise SystemExit("ingest JSON must be an object")
        print(json.dumps(dataset.ingest(**payload), ensure_ascii=False, indent=2))
    elif action == "approve" and len(args) == 2:
        try:
            validation = json.loads(args[1])
        except json.JSONDecodeError as exc:
            raise SystemExit("validation must be JSON") from exc
        print(json.dumps(dataset.promote(args[0], validation=validation), ensure_ascii=False, indent=2))
    elif action == "reject" and len(args) >= 2:
        print(json.dumps(dataset.reject(args[0], reason=" ".join(args[1:])), ensure_ascii=False, indent=2))
    elif action == "evaluate" and len(args) == 1:
        print(json.dumps(dataset.evaluate(args[0]), ensure_ascii=False, indent=2))
    elif action == "aggregate":
        print(json.dumps(dataset.aggregate_candidates(), ensure_ascii=False, indent=2))
    elif action == "aggregate-ingest":
        print(json.dumps(dataset.ingest_consensus_candidates(), ensure_ascii=False, indent=2))
    elif action == "delete" and len(args) == 1:
        print(json.dumps(dataset.delete(args[0]), ensure_ascii=False, indent=2))
    elif action == "training-pairs":
        print(json.dumps(dataset.approved_training_pairs(), ensure_ascii=False, indent=2))
    else:
        raise SystemExit("usage: teacher-data list|ingest JSON|aggregate|aggregate-ingest|evaluate ID|approve ID VALIDATION_JSON|reject ID REASON|delete ID|training-pairs")


def learning_jobs_command(action: str, args: list[str]) -> None:
    from src.ai.native.learning_jobs import LearningJobManager
    manager = LearningJobManager(ROOT)
    if action == "list":
        print(json.dumps(manager.list(), ensure_ascii=False, indent=2))
    elif action == "start":
        import argparse
        parser = argparse.ArgumentParser(prog="dc-m ai native jobs start")
        parser.add_argument("--epochs", type=int, default=20)
        parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.json"))
        parser.add_argument("--without-teachers", action="store_true")
        parser.add_argument("--auto-promote", action="store_true")
        parsed = parser.parse_args(args)
        job = manager.create_job(
            config_path=parsed.config,
            epochs=parsed.epochs,
            include_approved_teachers=not parsed.without_teachers,
            auto_promote=parsed.auto_promote,
        )
        print(json.dumps(manager.start_job(job["id"]), ensure_ascii=False, indent=2))
    elif action == "show" and len(args) == 1:
        print(json.dumps(manager.get(args[0]), ensure_ascii=False, indent=2))
    elif action == "cancel" and len(args) == 1:
        print(json.dumps(manager.cancel_job(args[0]), ensure_ascii=False, indent=2))
    elif action == "promote" and len(args) == 1:
        print(json.dumps(manager.promote(args[0]), ensure_ascii=False, indent=2))
    elif action == "rollback" and len(args) == 1:
        print(json.dumps(manager.rollback(args[0]), ensure_ascii=False, indent=2))
    else:
        raise SystemExit("usage: learning-jobs list|start [--epochs N] [--config FILE] [--without-teachers] [--auto-promote]|show ID|cancel ID|promote ID|rollback ID")


def model_tests_command(action: str, args: list[str]) -> None:
    from src.ai.testing.model_suite import ModelTestSuite
    suite = ModelTestSuite(ROOT)
    if action in {"", "list"}:
        print(json.dumps(suite.list_suites(), ensure_ascii=False, indent=2))
    elif action == "inspect":
        print(json.dumps(suite.inspect(), ensure_ascii=False, indent=2))
    elif action == "backend" and len(args) == 1:
        print(json.dumps(suite.backend(args[0]), ensure_ascii=False, indent=2))
    elif action == "state":
        import argparse
        parser = argparse.ArgumentParser(prog="dc-m ai test state")
        parser.add_argument("--context", type=int, default=512)
        parser.add_argument("--tokens", type=int, default=8)
        parsed = parser.parse_args(args)
        print(json.dumps(suite.opaque_slot_state(context_size=parsed.context, max_new_tokens=parsed.tokens), ensure_ascii=False, indent=2))
    else:
        raise SystemExit("usage: model-tests list|inspect|backend cpu|gpu|npu|state [--context N] [--tokens N]")


def external_memory_benchmark_command(args: list[str]) -> None:
    if len(args) != 1:
        raise SystemExit("usage: external-memory-benchmark TASKS.json")
    task_path = Path(args[0]).expanduser()
    try:
        tasks = json.loads(task_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"could not read benchmark task JSON: {exc}") from exc
    if not isinstance(tasks, list):
        raise SystemExit("benchmark task file must contain a JSON array")
    from tempfile import TemporaryDirectory

    from src.ai.external.llama_inference import infer, model_inspect
    inspection = model_inspect()
    if not inspection.get("model_found") or not inspection.get("runtime_found"):
        raise SystemExit("external model or llama.cpp runtime unavailable; inspect the configured model")
    with TemporaryDirectory(prefix="dc-m-external-memory-bench-") as temp_dir:
        from src.ai.external.memory_benchmark import run_memory_comparison
        report = run_memory_comparison(
            tasks, infer=infer, memory_root=temp_dir,
            model_id=str(inspection.get("model_label", "external-model")),
        )
    report["model_fingerprint"] = inspection.get("sha256")
    report["runtime_kind"] = inspection.get("runtime_kind")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def feature_freeze_command(args: list[str]) -> None:
    from src.foundations.runtime.feature_freeze import FeatureFreezeController

    controller = FeatureFreezeController(ROOT / "configs" / "feature_freeze.json")

    def parse_state(value: str) -> bool:
        normalized = value.strip().lower()
        if normalized in {"on", "freeze", "frozen", "true", "1"}:
            return True
        if normalized in {"off", "unfreeze", "unfrozen", "false", "0"}:
            return False
        raise SystemExit("freeze state must be on or off")

    if not args or args[0] == "status":
        print(json.dumps(controller.status(), ensure_ascii=False, indent=2, sort_keys=True))
        return
    if args[0] == "global" and len(args) >= 3:
        frozen = parse_state(args[1])
        reason = " ".join(args[2:]).strip()
        result = controller.set_global_frozen(frozen, reason=reason, actor="host_cli")
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return
    if args[0] == "set" and len(args) >= 4:
        feature = args[1]
        frozen = parse_state(args[2])
        reason = " ".join(args[3:]).strip()
        result = controller.set_frozen(feature, frozen, reason=reason, actor="host_cli")
        print(json.dumps({"feature": feature, **result}, ensure_ascii=False, indent=2, sort_keys=True))
        return
    raise SystemExit(
        "usage: freeze status | freeze global on|off REASON | freeze set FEATURE on|off REASON"
    )


def token_candidates_command(action: str, args: list[str]) -> None:
    """Manage user-curated tokenizer pieces; approval never mutates model weights."""
    from src.ai.native.token_candidates import TokenCandidateStore

    store = TokenCandidateStore(ROOT / "data" / "token_candidates.jsonl")
    if action == "list":
        status = args[0] if args else None
        if len(args) > 1:
            raise SystemExit("usage: token-candidates list [candidate|approved|rejected]")
        print(json.dumps(store.list(status=status), ensure_ascii=False, indent=2))
    elif action == "add" and args:
        result = store.add(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif action == "approve" and len(args) == 1:
        print(json.dumps(store.approve(args[0]), ensure_ascii=False, indent=2))
    elif action == "reject" and len(args) >= 2:
        print(json.dumps(store.reject(args[0], reason=" ".join(args[1:])), ensure_ascii=False, indent=2))
    elif action == "training-tokens" and not args:
        rows = store.list(status="approved")
        print(json.dumps({
            "approved_count": len(rows),
            "tokens": [row["token"] for row in rows],
            "note": "Training includes only approved pieces that also occur in the selected training split.",
        }, ensure_ascii=False, indent=2))
    else:
        raise SystemExit(
            "usage: token-candidates list [status]|add TOKEN...|approve ID|reject ID REASON|training-tokens"
        )



def demonstration_command(action: str, args: list[str]) -> None:
    from src.foundations.execution.demonstration_store import demonstration_cli_command

    demonstration_cli_command(action, args, ROOT)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: runtime_cli.py freeze status|global on|off REASON|set FEATURE on|off REASON|provider-registry list|show ID|trust ID|teacher-data ...|demo start|step|finish|list|search|show|export|token-candidates list|add TOKEN...|approve ID|reject ID REASON|training-tokens|model-tests ...|external-memory-benchmark TASKS.json|detect|session BACKEND|health BACKEND [SECONDS]|memory-compute status|run JSON_PROGRAM|solve JSON_TASK|benchmark [REPEATS]|state-response [--snapshot-count 12..120]|media inspect PATH [--snapshot-limit 12..120] [--sample-fps 1..120] [--scene-threshold 0.05..0.95]|forecast --scenario JSON_OR_@FILE [--svg OUT.svg] [--compact]|route status|choose|benchmark|auto|agent-action ACTION [JSON]|memory ...|md-cache list|retention|put|consolidate|recent|context list|append [--family FAMILY] TEXT|read ID|feedback show [LIMIT]|context-policy summary|decide ...|observe ...|self-tuning show|set KEY INTEGER|self-reflection status|solve EXPRESSION [MODEL_ANSWER]|benchmark")
    command = sys.argv[1]
    if command == "freeze":
        feature_freeze_command(sys.argv[2:])
    elif command == "detect":
        print(json.dumps(detect(), ensure_ascii=False))
    elif command == "session" and len(sys.argv) >= 3:
        session(sys.argv[2])
    elif command == "health" and len(sys.argv) >= 3:
        health(sys.argv[2], int(sys.argv[3]) if len(sys.argv) >= 4 else 5)
    elif command == "memory-compute" and len(sys.argv) >= 3:
        from src.memory_compute_runtime import command as memory_compute_command
        memory_compute_command(sys.argv[2], sys.argv[3:])
    elif command == "memory" and len(sys.argv) >= 3:
        memory_command(sys.argv[2], sys.argv[3:])
    elif command == "md-cache" and len(sys.argv) >= 3:
        md_cache_command(sys.argv[2], sys.argv[3:])
    elif command == "context" and len(sys.argv) >= 3:
        context_command(sys.argv[2], sys.argv[3:])
    elif command == "feedback" and len(sys.argv) >= 3:
        feedback_command(sys.argv[2], sys.argv[3:])
    elif command == "context-policy" and len(sys.argv) >= 3:
        context_policy_command(sys.argv[2], sys.argv[3:])
    elif command == "self-tuning" and len(sys.argv) >= 3:
        self_tuning_command(sys.argv[2], sys.argv[3:])
    elif command == "self-reflection" and len(sys.argv) >= 3:
        self_reflection_command(sys.argv[2], sys.argv[3:])
    elif command == "tool" and len(sys.argv) >= 3:
        tool_command(sys.argv[2], sys.argv[3:])
    elif command == "memory-view" and len(sys.argv) >= 3:
        memory_view_command(sys.argv[2], sys.argv[3:])
    elif command == "state-response":
        state_response_command(sys.argv[2:])
    elif command == "smol-memory":
        smol_memory_command(sys.argv[2:])
    elif command == "external-memory-benchmark":
        external_memory_benchmark_command(sys.argv[2:])
    elif command == "provider-registry":
        provider_registry_command(sys.argv[2] if len(sys.argv) > 2 else "list", sys.argv[3:])
    elif command == "learning-jobs":
        learning_jobs_command(sys.argv[2] if len(sys.argv) > 2 else "list", sys.argv[3:])
    elif command == "model-tests":
        model_tests_command(sys.argv[2] if len(sys.argv) > 2 else "list", sys.argv[3:])
    elif command == "teacher-data":
        teacher_data_command(sys.argv[2] if len(sys.argv) > 2 else "", sys.argv[3:])
    elif command == "token-candidates":
        token_candidates_command(sys.argv[2] if len(sys.argv) > 2 else "list", sys.argv[3:])
    elif command == "demo":
        demonstration_command(sys.argv[2] if len(sys.argv) > 2 else "list", sys.argv[3:])
    elif command == "media":
        media_command(sys.argv[2:])
    elif command == "forecast":
        virtual_forecast_command(sys.argv[2:])
    elif command == "forecast-compare":
        forecast_comparison_command(sys.argv[2:])
    elif command == "route" and len(sys.argv) >= 3:
        route_extension_command(sys.argv[2], sys.argv[3:], health_callback=health)
    elif command == "agent-action" and len(sys.argv) >= 3:
        agent_action_command(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(f"unknown or incomplete command: {command}")


if __name__ == "__main__":
    main()
