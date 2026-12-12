```text
鬱病で設備も足りないし、買う為の
金も足りないし、そもそも人材も足りないし
Gemini HydrogenとGPT-6 lunaの規約は
蒸留に見せかけた競合威圧のクソなので
このプロジェクトは凍結されました
引き継ぐ方が居たら勝手に引き継いで欲しいです
何て恵まれてるんだと恨みます
```

> 整理済みの予定・候補・仕様・旧予定の全体案内は [docs/INDEX.md](docs/INDEX.md) を参照してください。

---

# DC-M — DC-M01 project

**Formal system name:** DC-M.
**H-Net/HMDLM model family:** Scales of Memory (`SoF-V0.1`; H-Net structural segmentation and HMDLM hierarchical masked diffusion remain independent components).

**Repository/project identifier:** DC-M01.
**TinyCharGRU:** the current small native development model and checkpoint lineage; it is not the formal name or completed final architecture.

DC-M is developed around a Dynamic Memory world, shared Spatial World semantics, and a host-validated execution foundation. TinyCharGRU's shared-GRU path is the current Native development/checkpoint baseline, not a fixed final topology. The current configured resident provider is external `qwen35-memory`; `tinychargru` remains registered as the native provider/fallback. Configuration does not prove that a resident process is currently running or healthy.

## Entry points

- **Primary CLI:** `npx DC-M <command>` through `cli/dc-m.js`. Discover commands with `npx DC-M capabilities list`.
- **Resident service:** `npx DC-M core start` / `npx DC-M core status` / `npx DC-M core stop`.
- **Chat:** `npx DC-M ai chat`.
- **Native model training:** `npx DC-M ai native train --epochs=60`; inspect with `npx DC-M ai native status`.
- **Development/compatibility:** `python -m src.runtime_cli <command>`.
- **SmolLM2 memory-bridge experiment:** `python -m src.runtime_cli smol-memory "What do you observe about the current runtime?"`. This is a separate external-model experiment; it does not select or replace the configured resident provider.

Training creates an isolated candidate job. Evaluation and explicit promotion are separate steps; a successful training command does not automatically change the active checkpoint.

## Authoritative project documents

| Document | Purpose |
|---|---|
| [Master implementation plan](docs/2026-11-13_master-implementation-plan.md) | One source of truth for P0–P7 order, dependencies and completion gates |
| [Dynamic Memory system architecture amendment](docs/2026-11-21_dynamic-memory-system-architecture-amendment.md) | Unified Dynamic Memory / Spatial World / cost-aware backend learning / Static World / teacher roles |
| [Active Path](docs/ACTIVE_PATH.md) | Current runtime entrypoints, ownership and Active/Experimental boundary |
| [Execution Queue](docs/EXECUTION_QUEUE.md) | Immediate engineering and validation order |
| [Commands](docs/COMMANDS.md) | CLI command mapping and compatibility boundaries |
| [Foundation architecture](docs/FOUNDATION_ARCHITECTURE.md) | Canonical ownership of AI, memory, compute, learning and execution |
| [Training/research plan](docs/2026-11-15_p1-p6-training-research-and-p0-plan.md) | Dataset quality, curriculum, phase readiness, resource guardrails |
| [Unified inference architecture](docs/2026-11-28_unified-inference-architecture.md) | UICL, method composition and inference-layer contracts |
| [Unified inference learning sequence](docs/2026-11-28_unified-inference-learning-sequence.md) | T0–T14 data, training, evaluation and promotion dependencies |
| [Integrated runtime/reasoning architecture](docs/2026-11-29_integrated-runtime-reasoning-architecture.md) | Burn/StarPU, H-Net/HMDLM, LRT/DiffuPlan/CID/AP-MDM and Host ownership boundaries (historical NCM details superseded) |
| [Research source index](docs/2026-11-28_research-sources-index.md) | Research paper identities, status labels, compatibility and evidence limits |
| [Native compute status](docs/2026-11-16_native-compute-implementation-status.md) | Rust/C++ implementation, tests, measurements and open verification |
| [Native compute design](docs/2026-11-16_native-compute-and-multiscale-architecture.md) | Compute replacement and isolated architecture candidates |
| [History archive](docs/history/) | Exact pre-cleanup document snapshots and dated records |

## Architectural boundaries

- TinyCharGRU's shared-GRU path is the current Native development baseline and remains useful for compatibility/ablation; DC-M's final topology is selected against the common Dynamic Memory / Spatial World contract, cross-modal quality and measured resource cost.
- Qwen/llama.cpp is an external inference/reference route. Its opaque internal recurrent/KV state is not treated as DC-M-native memory.
- `TaskTree` owns workflow lifecycle. `MemoryWorkbench` owns typed memory, evidence, references and proposals. GRU hidden state and Effective Neuron state are separate domains.
- CPU is the correctness reference. GPU/NPU/Vulkan routes require actual dispatch, parity and end-to-end measurements including data transfer/synchronization. Software Vulkan such as llvmpipe is not hardware acceleration.
- Model proposals cannot grant themselves execution or approval. Android/PRoot is not an OS-enforced sandbox; arbitrary code execution remains disabled until the isolation and benchmark gates pass.
- Logical memory layouts and workspace slots do not physically relocate OS RAM pages or PyTorch tensors.

## Runtime and compute status

- `configs/runtime.json` currently selects `qwen35-memory`; `tinychargru` remains registered as native fallback. The configured IQ4_NL GGUF and F16 mmproj were present at the profile paths during the 2026-11-17 filesystem check. This is not a live provider-health check.
- Memory Compute uses caller-owned typed buffers and the Rust vector ABI when available. The tested Android workloads measured 2.00×–4.25× p50 versus Python with exact output parity for those cases; do not generalize beyond the benchmarked workloads.
- New Effective Neuron/BPE/GRU Rust FFI exports require a real Cargo release build and parity run. The installed shared library had not yet been rebuilt at the last recorded verification.
- Vulkan resident-worker source and fake-worker tests exist; C++ syntax-only and GLSL/SPIR-V validation pass, while native linking and physical-GPU execution remain unverified.
- Rust GRU-step inference is opt-in; NumPy remains default pending target-device parity/performance results.
- Android OpenCL/LiteRT sidecar build and device probes remain pending. Do not claim NPU execution until the packaged runtime and on-device probe pass.

See [Active Path](docs/ACTIVE_PATH.md), [Execution Queue](docs/EXECUTION_QUEUE.md) and the detailed [compute status](docs/2026-11-16_native-compute-implementation-status.md) for the live status. This README intentionally avoids duplicating dated benchmark logs and per-experiment histories.

## Architecture navigation

- [JIT Root Structure Plan (JRSP)](docs/JIT_ROOT_STRUCTURE_PLAN.md) — JIT / Root / Structure / Planの横断案内。実装コードは`src/`、テストは`tests/`に分離。
- [Master implementation plan](docs/2026-11-13_master-implementation-plan.md) — 全体phase順序・依存関係・完了判定の正本。
- [Active Path](docs/ACTIVE_PATH.md) / [Execution Queue](docs/EXECUTION_QUEUE.md) — 現在の実行経路と直近作業。

## Verification

Lightweight local checks:

```bash
python -m compileall -q src scripts tests
python -m unittest discover -s tests -q
git diff --check
```

A full suite pass, release build, target-device accelerator check, model-quality gate and security/isolation gate are separate verification claims. Record their exact scope and output rather than inferring them from source compilation or a focused test subset.

## Historical baseline

The earlier README described the project as a TinyCharGRU-only baseline and included 2026-10-30-era benchmark results and runtime claims that no longer describe the configured provider/backend state. Its complete pre-cleanup text is preserved at [docs/history/README.before_cleanup_2026-11-17.md](docs/history/README.before_cleanup_2026-11-17.md).
