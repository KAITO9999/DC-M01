# HMDLM Integration and NCM/HDLM Replacement

Updated: 2026-12-09 (JST)

## Decision

HMDLM (Hierarchical Masked Diffusion Language Models, arXiv:2610.29255) replaces both:
- DC-M's planned NCM semantic/residual-code hierarchy and generator.
- The separate HDLM semantic-cluster diffusion candidate.

HMDLM is the only active hierarchical masked-diffusion architecture. H-Net remains independent and owns dynamic structural chunking. GraphPlan remains responsible for hard dependencies and readiness. HMDLM priority labels are not semantic clusters, H-Net tree depth, Residual-VQ levels or DAG edges.

## Paper-aligned algorithm implemented

The local reference implements the paper's main two-stage mechanism:

1. A single absorbing mask jointly corrupts each position's token ID and hierarchy label.
2. A shared bidirectional RoPE Transformer backbone processes the corrupted pair.
3. The hierarchy head predicts a distribution over per-position priority levels.
4. Per-level reverse reveal probabilities are combined with the hierarchy distribution as lambda_k(t) * g_k(t); unrevealed positions remain masked.
5. The second pass recomputes the shared backbone using the updated hierarchy state, then the token head predicts token IDs conditioned on that state.
6. The training objective includes weighted token NLL, hierarchy NLL and reveal-rate consistency.

The schedule supports:
- Linear-offset schedules. The default two-level configuration uses offsets (0.0, 0.2), matching the paper's LM1B-style schedule.
- Per-level power schedules, for task-specific schedules such as the paper's WikiHow-style experiments.
- Explicit per-level offsets/powers for multi-level tasks. Automatically spaced offsets for K > 2 are a DC-M extension, not a claim of exact paper reproduction.

## Local implementation

| Component | File | Status |
|---|---|---|
| Model, shared backbone, two heads, joint corruption, reverse sampling and objective | src/ai/native/hmdlm.py | Implemented |
| Sequence contract, explicit hierarchy labels, frequency labeler and padding | src/ai/native/hmdlm_data.py | Implemented |
| Approved-data trainer and candidate checkpoint writer | scripts/train_hmdlm.py | Implemented |
| Checkpoint/tokenizer identity contract | src/ai/native/tokenizer_contract.py | Implemented |
| Provider loader and inference | src/ai/native/diffusion_provider.py | Implemented |
| Provider registration | src/core_runtime/providers.py | Updated to native-masked-diffusion |
| HMDLM model/data/trainer/provider tests | tests/test_hmdlm.py, tests/test_hmdlm_data.py, tests/test_train_hmdlm.py, tests/test_diffusion_provider_hmdlm.py | Implemented and focused tests pass |

The provider retains BLT-D as an independent byte-latent baseline. It does not treat BLT-D as part of HMDLM.

## Data and label contract

The trainer accepts JSONL records containing:
- token_ids and hierarchy_ids, or
- text, or
- prompt and completion.

Every record must include source-family provenance. The trainer requires explicit train, validation and test files, a SHA-256 approval manifest, and source-family-disjoint splits. The test split is evaluated only after training.

The default deterministic labeler assigns rarer tokens higher priority within each sentence. For conditional prompt/completion records, the two segments are labeled independently so prompt labels can be reconstructed from the prefix at inference. This is a DC-M labeler implementation; task-specific labels should be supplied for structured tasks such as Sudoku or GraphPlan-derived execution.

No source is downloaded automatically. No acquisition permission is enabled. No project dataset has been trained in this change.

## Runtime and cache contract

HMDLM uses bidirectional full-sequence context. Changing token or hierarchy masks can change representations across the sequence. Therefore:
- Do not reuse causal autoregressive K/V state as if it were invariant.
- The former NCM dKV cache implementation has been removed.
- Full recomputation is the correctness baseline.
- Any future partial cache must identify immutable conditioning, mask pattern, timestep, model/tokenizer revision and hierarchy identity, and must prove output equivalence.

The current provider uses the configured HMDLM denoising-step count and the checkpoint's labeler. A checkpoint using provided hierarchy labels requires an explicit prompt hierarchy setting; the frequency labeler can derive prompt labels directly.

## Removed NCM/HDLM implementation

Removed from active code:
- NCM-specific diffusion/generator and published residual-VQ codec modules.
- NCM semantic token-stream format and NCM-specific data builder.
- NCM dKV cache.
- H-Net/NCM latent and H-Net composition adapters.
- RQ-MoE adapter tied to the removed NCM quantizer.
- NCM training, dataset-building and LiteRT export scripts.
- NCM-specific tests and the old NCM/H-Net LiteRT graph session.

Generic tokenizer fingerprinting was extracted to tokenizer_contract.py and remains in use by SFT and inference checkpoints. The generic iterative refinement path remains as a separate inference heuristic; it is not an HMDLM implementation.

## H-Net and GraphPlan boundaries

- H-Net: structural segmentation, dynamic chunk boundaries and parent/child chunk representation.
- HMDLM: per-position priority prediction and probabilistic reveal order.
- GraphPlan: hard prerequisites, dependency edges, readiness and execution legality.

HMDLM may consume priority labels derived from GraphPlan later, but GraphPlan must enforce dependencies independently. No H-Net/HMDLM composition or GraphPlan labeler has been implemented yet.

## Verification and remaining work

Verified:
- HMDLM schedule, joint masking, padding exclusion, two-pass execution, loss backpropagation, bidirectional context and complete reverse reveal.
- Data-label contract and padding.
- Tiny approved-manifest training run; checkpoint reloads through the native provider.
- Provider HMDLM status/chat path and explicit-labeler guard.
- Focused regression batch: 122 tests passed, including H-Net/BLT-D and LiteRT export tests after a small H-Net export-guard correction.

Not yet verified/completed:
- Full repository test suite.
- Paper-scale training or reproduction of reported benchmark results.
- Comparative quality/latency/memory benchmark against MDLM, HDLM, BLT-D or DiffuMamba-H.
- HMDLM LiteRT export and Android runtime integration.
- H-Net/HMDLM composition, GraphPlan-derived labelers, MoE routing or cache optimization.
- Active provider switch or checkpoint promotion.

The current implementation is a small DC-M reference and must not be described as a trained or paper-scale HMDLM reproduction.
