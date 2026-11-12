# DC-M01 Foundation & Access Implementation Plan

Updated: 2026-11-05

## Intent

DC-M is a system of reusable foundations and access interfaces, not a synonym for TinyCharGRU. TinyCharGRU is the first native model. External AI intake/state experiments and native learning/distillation are distinct paths over shared memory, compute, learning and execution foundations.

## Ownership

- Core Runtime: lifecycle, capability discovery, dependency checks, provider orchestration.
- Native Learning: DC-M-owned model, weights/state, training, distillation, candidate-material evaluation.
- External Intake: third-party adapters limited to runtime-exposed inference/session/state capabilities.
- Shared Memory: typed state, workspace, graph/history, persistence, snapshots/restore.
- Shared Compute: executor contracts, parity, routing and metrics.
- Shared Learning: feedback/evaluation/job metadata; reward and resource cost remain separate.
- Shared Execution: bounded actions, host validation, permission and audit.
- Interfaces: CLI first; API/dashboard should expose the same capabilities.

Dependency direction: interfaces → Core/capability resolver → foundations/provider adapters. Shared foundations must not depend on TinyCharGRU-specific training code.

## External-state experiment

Evidence tiers: (1) prompt/context/history bridge, (2) runtime-managed session/cache continuity, (3) verified DC-M-managed inference-state read/write/restore, (4) physical tensor/cache/RAM placement. Do not claim a higher tier from lower-tier evidence. Compare fixed model/task/prompt/generation budget, measuring correctness, cross-turn recall, continuity, latency, context cost, memory cost and failures. Inspect llama.cpp state interfaces; if unsupported, keep the bridge as a baseline and document the limit.

## Native learning direction

Collect teacher outputs through authorized interfaces; preserve model/version/source/time/task/provenance; treat outputs as candidates, not truth; filter and cross-check; distill accepted material; train and evaluate held-out/regression/transfer tasks. AI may propose collection tasks, but host controls permissions, budgets, provenance and validation. Promote only verified candidates and retain rollback/rejected evidence. Autonomous acquisition and multi-teacher distillation are roadmap items.

## Delivery stages

### A — Capability access (current)
- [x] Namespace commands while retaining legacy aliases.
- [x] Standardize runtime startup documentation on `DC-M start`; expose compact Core Runtime access as `DC-M -c ...`; retain `core ...` compatibility routing.
- [x] Document the HTML dashboard access through `DC-M -html` and `interface dashboard` as equivalent public routes.
- [x] Machine-readable capability catalog with status/integration boundaries.
- [x] `capabilities list`, `show <id>`, and `json`.
- [x] Add native runtime status and compute status aliases.
- [x] Add built-in provider manifest registry and provider list/show CLI access.
- [x] Add provenance-preserving teacher candidate intake, explicit validation promotion/rejection, and approved-only training-pair export.
- [x] Add paired external baseline versus DC-M logical-memory benchmark harness.
- [ ] Replace static capability index with live registry/health discovery.

Acceptance: runnable entries map to handlers; roadmap entries have no runnable command; tests cover mappings/status.

### B — Provider-neutral Core
- [x] Provider manifest contract and deterministic registry/list/show.
- [x] Resident startup validates configured provider IDs and dispatches TinyCharGRU or the SmolLM2 logical-memory provider without silent fallback.
- [x] Add persisted provider selection command (`core providers select <id>`), blocked while service PID is active.
- [x] Full provider contract: factory initialization, request handling, status/health response, close/shutdown.
- [x] Move provider dispatch and lifecycle supervision to registry + ProviderSupervisor; keep src.agent_runtime as a thin service entry.
- [x] Register TinyCharGRU as default provider through the supervisor, preserving current socket protocol.
- [x] Wire the SmolLM2 logical-memory adapter as an opt-in resident provider; report its experimental and logical-memory-only boundary.
- [x] Define generic third-party factory/session contract and dynamic local provider discovery with explicit package-hash trust.
- [x] Lifecycle, concurrent-start exclusion, failed-start cleanup, stop and recovery tests.

Acceptance: Core can start/stop a selected provider without importing concrete provider code; existing clients remain compatible.

### C — External state
- [x] Controlled baseline vs memory-assisted benchmark and task/model fingerprints at logical-memory bridge tier.
- [x] Report correctness, latency, per-task outcomes, and the evidence tier/claim boundary.
- [x] Inspect the configured llama.cpp build and confirm its supported slot-state API.
- [x] Live test slot save/erase/restore against the configured GGUF and llama-server 0.8.0.
- [ ] Test slot-state durability across server restart and malformed/corrupt snapshots; do not claim cross-restart or corruption recovery yet.

  - 2026-11-08 partial: local schema-2 snapshot integrity metadata, corrupt-file refusal, malformed metadata handling, and schema-1 compatibility are unit-tested. The live llama-server process-restart durability round-trip is still not verified; keep this acceptance item open. Full suite after local integrity changes: 736 tests, 1 skipped, 0 failures.

### D — Native learning
- [x] Teacher artifact/provenance schema, candidate validation state, explicit approve/reject and approved-only training-pair export.
- [x] Atomic JSONL writes and process-level lock for candidate-store updates.
- [x] Multi-teacher consensus reports, disagreement tracking, and pending-only candidate materialization; consensus does not auto-approve.
- [x] Isolated learning jobs, job-start checkpoint snapshots, baseline/candidate evaluation, stale-promotion refusal, hash-guarded promotion/rollback.
- [x] Host-controlled allowlist acquisition broker with provenance/license/size limits; operational acquisition remains disabled while source allowlist is empty and SAF is disconnected.
Acceptance: unverified data cannot promote; reward cannot offset cost; rollback tested.

### E — Unified interfaces
- [ ] Live-registry capability catalog, API list/detail/status, dashboard links/status.
- [ ] API/CLI parity, permission-denial and missing-backend tests.

## Verified boundary

CLI namespace routing, capability catalog, provider metadata registry, teacher-artifact intake/promotion gate, and external logical-memory benchmark are implemented. Provider-neutral lifecycle supervision is in src/core_runtime/supervisor.py; dynamic provider packages require explicit code-hash trust. Teacher consensus, isolated learning jobs, checkpoint snapshots, evaluation-gated promotion, guarded rollback, and dashboard raw/delete controls are implemented. A live llama-server 0.8.0 slot save/erase/restore round-trip passed against the configured 229,119,360-byte SmolLM2 GGUF; this verifies only opaque same-model state continuity, not hidden activations or TinyCharGRU conversion. System SAF is still unconnected and the acquisition source allowlist is empty, so autonomous teacher selection/acquisition remains inactive.


## Planned external integration — HyAI

- [ ] Add a bidirectional HyAI/DC-M adapter contract with dedicated APIs and mutual authentication.
- [ ] HyAI may call DC-M as an inference/logical-memory Provider; DC-M may call only scoped HyAI state/task capabilities through its approved adapter.
- [ ] Pairing, challenge-response, TLS identity verification, short-lived scoped credentials, replay prevention, revocation, and audit are required before live connection.
- [ ] Keep MCP integration explicitly pending until the HyAI Gateway/MCP adapter is implemented and verified.

Design detail: `docs/2026-11-05_hyai-mutual-auth-integration-plan.md`. This is a roadmap item, not implemented functionality.
