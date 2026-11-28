# 2026-11-29 Runtime implementation work log

## Cache

- Branch: `work/2026-11-29-p0-p1-runtime`
- Scope: user-authorized continuation of P0, P0.5, P1, OS isolation, pre-comparison H-Net→NCM→H-Net scaffold, Burn × StarPU/DARTS.
- Fixed pool contract: exactly 2 base slots: reception/idle 1 + execution 1. No additional minimum-idle floor. Extra execution slots are bounded and explicit.
- Do not merge/promote until focused tests and source/diff audit pass.

## Implemented in this branch

1. Corrected master plan §19 slot semantics: base pool is total 2, reception/idle + execution; holding cost begins at slot 3; reception remains protected.
2. Corrected queue and runtime planning docs so Burn and StarPU/DARTS are complementary, with Burn CPU operations called from StarPU CPU codelets as the first integration target.
3. Moved H-Net→NCM→H-Net adapter/round-trip scaffold ahead of matched comparison. The pre-comparison gate now covers chunk boundaries, lengths, masks, level metadata, codebook identity, generated residual separation, variable-length fixtures and leakage rejection.
4. Added `src/foundations/execution/peer_slots.py`:
   - fixed base reception slot + base execution slot;
   - bounded additional execution slots;
   - acquire/release ownership;
   - draining/removal after active task release;
   - failed-slot recovery;
   - close/wakeup semantics;
   - detached inspection snapshot.
5. Connected `DuplexTaskManager` to `PeerSlotPool`: queued work acquires an execution slot; the reception slot is never consumed by background work; dynamic execution slots can be added/removed within the configured worker ceiling.
6. Added focused peer-slot and duplex integration tests plus a focused GitHub Actions workflow.

## Not yet implemented

- P0: the explicit proposal/pending-trace path exists, but ordinary model tool-selection remains disconnected and the current 26-token checkpoint cannot emit the required JSON protocol. No new candidate checkpoint was trained or promoted.
- P0.5: typed inbox/provenance/expiry, occupancy/context/KV accounting, thermal/resource admission, holding-cost and attributable-failure x1.05 events, Toggle Notebook, Timer, immutable composite snapshot, race/deadlock/starvation/restore tests remain open.
- P1: full source/license/provenance audit, family-disjoint splits, independent holdout, manifest/hash, deterministic run identity, resume equivalence, candidate restore/rollback and resource preflight remain open.
- OS isolation: current Virtual Linux runner is application-policy plus selected per-process limits, not an OS security boundary. No verified bwrap/Landlock/seccomp/cgroup backend is installed or proven on Android/Termux. Do not enable arbitrary code execution.
- H-Net: only the integration contract/order has been updated; no H-Net/NCM adapter source code has been added yet.
- Burn/StarPU: planning is corrected; no Burn dependency/runtime or StarPU/DARTS source adapter has been added yet. Existing Rust wgpu/Vulkan/NumPy/PyTorch paths remain unchanged.

## Verification

- A GitHub Actions run was created for the focused peer-slot tests, but it concluded `failure` with no step records available from the Actions API. The failure cause is unknown; therefore no test is claimed as passed.
- Source changes have not yet been run through the repository's full Python suite, Ruff, Cargo tests, or OS-level adversarial tests.
- The source files and test fixtures must be read back from this branch and audited before merge.

## Next steps

1. Diagnose the focused Actions failure; run peer-slot tests on a working Python 3.12 Linux runner.
2. Fix any test/code defects, then audit the manager/slot lock and cancellation paths.
3. Implement typed inbox and occupancy/resource admission reusing TaskTree and ResourceGovernor; do not add a second workflow or resource ledger.
4. Close P0 with protocol-capable candidate construction and host-only pending approval; do not enable autonomous execution.
5. Establish P1 provenance/split/manifest/resume/rollback primitives before training.
6. Build real Linux OS sandbox backend as a separate fail-closed execution backend; keep Android/Termux unsupported unless kernel enforcement is independently proven.
7. Build H-Net adapter/round-trip scaffold and deterministic shape/leakage fixtures before comparisons.
8. Audit Burn and StarPU upstream API/version/license/build requirements; then build Burn CPU + StarPU CPU codelet composition, preserving existing Python/NumPy as oracle.
9. Re-run full focused tests, full suite, Ruff, Cargo tests, logical audit, and compare branch against main before merge.

## Safety / merge gate

No autonomous tool execution, arbitrary shell/code execution, checkpoint promotion, active provider switch, or default runtime replacement is enabled by this work. Merge only after all implemented paths are verified; leave the remaining requested phases explicitly open rather than treating this first slice as completion.
