# 2026-11-15 — Repository trimming audit

## Scope and method

- Parsed 1,086 Python source files under src with Python AST; 0 parse errors.
- Compared static import edges across source, tests, and scripts.
- Checked unreferenced-module candidates against entry-point patterns, subprocess launch paths, dynamic registry/config use, and compatibility roles.
- Checked exact duplicate function bodies, Ruff unused imports, mutable class defaults, and broad exception handling.
- This is a conservative trim pass. A low static import count is not proof of dead code.

## Safe changes made

1. Removed two unused imports:
   - collections.abc.Callable from src/ai/native/acquisition.py
   - time from src/ai/native/lightweight_web_search.py
2. Annotated immutable class-level containers as ClassVar:
   - HTML void-tag set in lightweight_web_search.py
   - verification-order map in foundations/memory/workbench_tools.py
3. Narrowed the best-effort AST signature fallback in foundations/planning/repository_map.py from catch-all Exception to explicit malformed-AST/unparse exceptions.
4. Corrected the repository-map restore type error: non-string keys/non-dict records now raise TypeError.
5. Consolidated four duplicate streaming SHA-256 implementations into foundations/integrity.py. Vulkan GRU, external model profiles, and llama-server use the shared helper; reward_control retains its private method as a compatibility wrapper delegating to the shared helper.

## Candidates deliberately retained

The static scan found 10 modules with no ordinary static importer. They are not safe deletion candidates:

- src/runtime_cli.py — command-line entry point.
- src/foundations/execution/virtual_linux_child.py — subprocess module entry point.
- src/cli/memory_reallocation.py — CLI entry point.
- src/backend_stack/catalog.py — experimental backend inventory; referenced by tests and planning, not the active runtime selector.
- src/benchmarks/gpu_workload.py and foundations/compute/workload_benchmark.py — standalone benchmark entry points.
- src/model_inference.py, src/rapid_loop.py, and src/ai/native/server_manager.py — small compatibility/re-export modules.
- src/ai/external/server_manager.py — externally invoked server-management path.

These should remain until their external invocation contracts and compatibility value are explicitly retired.

## Structure risks (not split without approval)

Largest source files found:
- src/ai/native/train_sft.py — 1,857 lines.
- src/ai/external/dcm_memory_runtime.py — 1,493 lines.
- src/foundations/execution/problem_solving.py — 1,075 lines.
- src/runtime_cli.py — 956 lines.
- src/benchmark_dashboard.py — 945 lines.

They combine multiple responsibilities and are likely future split candidates. Per the project change policy, no large-file or central-hub split was performed without an approved impact plan.

## Remaining quality findings

Before the focused cleanup, Ruff reported 44 source findings:
- 2 unused imports (removed).
- 19 TRY004 exception-type suggestions.
- 9 import-order suggestions.
- 4 unnecessary casts.
- 3 deprecated typing imports.
- 2 mutable-default warnings (annotated as immutable class constants).
- 1 broad exception warning (narrowed).
- remaining small style/modernization findings.

Focused checks for F401, BLE001, RUF012, and TRY004 on the touched files now pass. No mass autofix was applied to unrelated modules.

## Decision

No entire module was deleted. The only code removed was provably unused imports and duplicate helper bodies. Entry points, compatibility aliases, experimental backend inventories, and historical evidence remain intact.

## 2026-11-15 follow-up

The backend and structured-output additions are recorded in docs/2026-11-15_backend-and-structured-output-followup.md. No broad source deletion was made: the OpenCL bridge, decision head and structured code-answer modules are new active candidates, while the Android app still awaits CI build/device verification. A fresh repository-wide dead-code audit remains open after these additions.


## 2026-11-15 — time-driven behavior trim

- Removed the one-hour auto-consolidation trigger and fixed 16-session trigger; maintenance now keys off active bytes, accumulated new-session bytes and measured resource pressure.
- Changed implicit 30-day history retention to unlimited and migrated legacy implicit defaults; explicit retention remains opt-in.
- Removed age-based ranking from Markdown history, ContextMemoryRegion, SpecialistMemoryStore and AdaptiveMemory. Retrieval/retention now use query relevance, importance, outcome, verification, reuse and stable insertion/archive order rather than timestamps.
- Replaced the removed all-or-nothing runtime latency decay with a user-specified piecewise-linear multiplier for positive verified-success reward: 100% through 10s, 80% at 30s, 60% at 1m, 50% at 10m, 40% at 20m, 30% at 40m, and a 20% floor from 60m onward. Failure/neutral reward is unchanged. Quality-only context comparisons remain unadjusted. Validation token-loss improvements feed a bounded success-only REINFORCE progress bonus; failed answers are not relabeled or rewarded.
- Kept timestamps for event ordering/measurement, explicit TTLs, startup/hang deadlines, process readiness polling and bandwidth rate limiting because these have protocol or safety semantics.


## Reward-policy correction (2026-11-15)

The earlier trim removed too much: generation speed is intentionally part of efficiency optimization. The restored path is success-only, piecewise-linear, and capped at a 20% multiplier after 60 minutes rather than a penalty that can erase long-task credit. Validation token-loss improvement is routed as a separate progress bonus to successful rollouts; it does not convert failed answers into successes or improve their failure reward.
