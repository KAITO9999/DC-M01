# 2026-12-02 — Diffusion-native tool execution and efficiency study

> **Status: RESEARCH / PLAN ONLY.** This document records a literature-backed design comparison. It does not enable model tool selection, execute tools, alter checkpoints, start training, or change the active runtime.
>
> **Authority:** `docs/2026-11-13_master-implementation-plan.md` remains the sole project-wide phase-order authority. The short-term queue is `docs/EXECUTION_QUEUE.md`.

## 1. Question and conclusion

Determine whether interleaved ReAct-style tool calls can destabilize diffusion-model generation, and identify the most efficient existing execution pattern.

**Conclusion:** tool calls do not inherently permute or reorder the token array. The actual risk is a mismatch between (a) a diffusion model's partially denoised, revisable sequence state and (b) an autoregressive-style controller that treats a serialized tool-call span as a hard stop, appends an observation, and resumes as if the sequence were a simple left-to-right transcript.

Potential failure mechanisms:
- dispatching a tool call before the action span has converged to a valid schema/argument set;
- mutating or extending the active denoising sequence with a tool result without rebuilding the conditioning/attention state;
- allowing future tool-response tokens to leak through bidirectional/block attention during training;
- treating a stale tool result as current after the model has revised the information need;
- discarding useful denoising work or repeating external calls after an observation arrives.

The evidence supports **risk of action-format instability and inefficient stop/resume**, not a universal claim that ReAct always damages diffusion generation. A trained diffusion agent can be more efficient than an autoregressive baseline, but needs diffusion-aware action boundaries, masking and execution control.

## 2. Evidence: diffusion agents and tool execution

### 2.1 The Bitter Lesson of Diffusion Language Models for Agentic Workflows (2026)

- Evaluates representative dLLMs including LLaDA and Dream in agentic settings, including BFCL tool calling and AgentBoard embodied tasks.
- Reports malformed or imprecise structured tool calls under diffusion noise, and repeated attempts / weak branching under temporal feedback.
- Finds dLLMs useful in non-causal roles such as memory summarization and tool selection, but weaker in causal, format-sensitive action execution.
- Important limitation: the study explicitly reports limited model/benchmark coverage and an inference-only analysis without task-specific fine-tuning or RL. It does not establish that all future diffusion agents fail.

Primary source: https://arxiv.org/abs/2601.12979
ACL Anthology: https://aclanthology.org/2026.acl-long.2036/

### 2.2 DLLM-Searcher / P-ReAct (2026)

- Identifies serial think → tool-call → wait as an end-to-end latency bottleneck for diffusion search agents.
- P-ReAct pre-fills the `<tool_call>` and `</tool_call>` boundary tokens and biases confidence ranking inside that span. This makes the tool-call span decode first while other reasoning continues during external search.
- Reports nearly 100% success in decoding the tool-call part first and approximately 15% inference acceleration over its ReAct comparison.
- Agentic SFT and Agentic VRPO are used to improve reasoning and strict tool-call formatting.
- Training masks tool-response spans in cases where bidirectional attention could otherwise expose future observations to generation positions. This is a concrete example of the sequence/attention consistency issue.
- Scope is search-agent workflows and the paper's tested block-diffusion setup; do not generalize the reported speedup to all DLMs or DC-M01.

Primary source: https://arxiv.org/abs/2602.07035

### 2.3 DLLM Agent: See Farther, Run Faster (2026)

- Controlled comparison uses the same DeepDiver workflow, tool APIs, prompts, action parser and matched trajectory training for AR and diffusion backbones.
- On a 110-question BrowseComp-zh subset, both agents report 15.5 accuracy. DLLM averages 6.7 tool calls and 13.0 turns, versus AR's 7.5 calls and 14.8 turns; reported invalid-action rate is higher for DLLM (6.4%) than AR (1.9%).
- The paper reports about 30% lower end-to-end latency in its benchmark setting. Its abstract also reports cases exceeding 8x; this should be treated as a case-specific upper result, not a general expectation.
- Ablations show that removing span-aware attention alignment reduces accuracy from 15.5 to 14.5 and increases invalid-action rate from 6.4% to 7.1%. This supports the importance of matching multi-turn span corruption and attention masks.
- The 110-question subset and relatively low absolute task accuracy limit broad generalization. Fewer calls do not mean better tool correctness in every workload.

Primary source: https://arxiv.org/abs/2602.07451

### 2.4 Continuous Interaction Diffusion (CID, 2026)

- Proposes a diffusion-native asynchronous runtime with separate Fact, Thought (Typed Cognitive Tensor), and Display channels.
- Information needs can launch read-only retrieval while denoising continues. Returned results are projected into evolving thought state; only affected cells need local reopening/revision, while unrelated work is preserved.
- Uses persistent bindings, request deduplication, freshness checks, cancellation/discard of obsolete work, a current-information equilibrium signal, and a final freshness barrier.
- The paper explicitly states that its first version focuses on read-only tools and makes **no empirical performance claims**. Treat CID as a promising architecture proposal, not a proven faster implementation.

Primary source: https://arxiv.org/abs/2608.10438

## 3. Existing execution patterns and efficiency trade-offs

| Pattern | How it executes | Main efficiency property | Main weakness |
|---|---|---|---|
| ReAct | Think → one action → wait/observe → think again | Highly reactive to unexpected results; simple baseline | Serial round trips and repeated context processing |
| ReWOO / plan-then-execute | Plan dependent calls first; workers collect results; solver integrates | Avoids repeated planning after every observation; parallelizes independent work | A wrong initial plan can propagate; less adaptive until a replan point |
| LLMCompiler / execution DAG | Planner emits dependency graph; ready tasks are dispatched concurrently; dependent tasks wait for inputs | Parallel execution of independent calls; streaming task dispatch | Planning/argument errors affect a larger batch; needs dependency and failure handling |
| P-ReAct (diffusion-specific) | Prioritize tool-call span; execute it while other denoising continues | Overlaps model compute with tool latency without injecting results into the active token span | Explicit serialized call boundary remains; needs trained/controlled call format |
| CID (diffusion-native proposal) | Read-only bindings run asynchronously; evidence is projected into a revisable thought state | Potentially overlaps retrieval with denoising and avoids repeated calls/recomputing unrelated regions | New architecture/training/runtime contract; no empirical results yet |

### Quantitative evidence (not directly comparable across benchmarks)

- **LLMCompiler (ICML 2024):** up to 3.7× latency speedup, 6.7× cost savings and about 9% accuracy improvement over ReAct on its evaluated function-calling tasks. It uses a planner, task-fetching unit and asynchronous parallel executor.
  - https://proceedings.mlr.press/v235/kim24y.html
- **ReWOO (2023):** reports 5× token efficiency and 4% HotpotQA accuracy improvement by separating planning from observations.
  - https://arxiv.org/abs/2305.18323
- **P-ReAct (2026):** approximately 15% inference acceleration in DLLM-Searcher.
  - https://arxiv.org/abs/2602.07035
- **DLLM Agent (2026):** approximately 30% end-to-end latency reduction in its BrowseComp-zh comparison, with equal reported accuracy but a higher invalid-action rate.
  - https://arxiv.org/abs/2602.07451

These results use different models, tasks, baselines and definitions of efficiency. They must not be ranked as if they came from one controlled benchmark.

## 4. Recommended candidate for DC-M01

**Recommended direction: a barriered asynchronous execution DAG, with P-ReAct-style early dispatch as the first diffusion-specific optimization and CID-style state projection as a later research candidate.**

This is a hybrid, not raw ReAct and not a full CID implementation immediately.

1. Keep the current typed ToolIntent/propose_action boundary. Do not encode executable plans as free-form XML or let arbitrary generated text directly invoke tools.
2. Model emits a proposal with stable task ID, tool ID, typed arguments, dependency IDs, expected output schema and freshness requirement.
3. Host validates schema, permission, budget, idempotency and approval. Host—not the model—owns actual execution.
4. TaskTree tracks dependency state. Dispatch independent read-only calls concurrently; dispatch dependent tasks only when their input references resolve.
5. During a diffusion step, allow source-independent denoising to continue after a fully validated action span is dispatched. Do not mutate the active token array with a raw observation.
6. Inject returned evidence at an explicit synchronization boundary. Initially use a separate observation/fact channel and recondition/re-denoise only the dependent regions. A later CID-style Typed Cognitive Tensor adapter can be evaluated against this baseline.
7. Deduplicate identical in-flight requests; tag every result with request key, source version, task ID and model-state generation. Discard or quarantine stale results and cancel obsolete work where safe.
8. Before termination, enforce a freshness barrier for required sources and independently verify the final result.

### Reuse existing DC-M01 ownership

- **P0 action protocol:** current critical path; keep checkpoints unchanged and keep execution disabled until the protocol-capable candidate and fail-closed trace gate pass.
- **TaskTree:** workflow/task dependencies and lifecycle. Do not add a second workflow manager.
- **VerifiedToolTraceStore:** request, dispatch, observation, provenance, parser/validator outcome and recovery trace. Do not add another evidence store.
- **MemoryWorkbench:** evidence access and source-linked memory.
- **ResourceBudget / ResourceGovernor:** admission, hard ceilings and resource accounting. Do not add another governor.
- **Host Action Gateway:** permission, approval, allowlist, schema validation and side-effect control.
- **P1 common data gate:** required before agentic SFT/RL or long training. Research and read-only runtime design can proceed without waiving the gate.

## 5. Staged experiment plan

### T0 — baseline and failure localization (read-only / no training)
Compare:
- serial ReAct;
- plan-then-execute / ReWOO-like;
- LLMCompiler-style dependency DAG with parallel read-only workers;
- P-ReAct-like early tool-span dispatch with denoising continuation.

Record identical task sets, seeds, model/checkpoint, context budget and resource budget.

### T1 — synchronization and state consistency
Test:
- dispatch only after strict schema/argument validation;
- observation appended only at a denoising barrier;
- separate fact channel versus raw transcript append;
- stale result arrival after a newer request;
- duplicate request deduplication;
- cancellation and resume after timeout/failure;
- training/inference attention-mask parity and future-observation leakage.

### T2 — CID-style localized state revision (research prototype only)
Only after T0/T1 are stable, compare:
- one-time fact injection;
- persistent fact binding with repeated projection;
- localized reopening of conflicting thought/display cells;
- full restart/re-denoising as a control.

Do not train a new Typed Cognitive Tensor or alter the active NCM representation before the interface and ablation show a measurable benefit.

### Required metrics
- final task correctness and evidence correctness;
- tool-call precision/recall, invalid-action rate, malformed-argument rate;
- unnecessary/duplicate calls and repeated interaction rounds;
- time-to-first-useful-result and end-to-end latency (P50/P95/P99);
- model-compute/tool-wait overlap ratio and useful denoising work retained;
- stale-result acceptance, cancellation correctness and recovery success;
- memory/compute/transfer/energy cost and reproducible trace lineage.

## 6. Decision gates and non-goals

- Research/low-load audits may proceed in parallel with existing P0/P1 preparation.
- The current project-wide critical path remains P0 protocol-capable action boundary → P0.5 peer-slot foundation → P1 common data/reproducibility gate.
- Do not enable autonomous tool execution, side-effecting tools, checkpoint promotion, or model training through this schedule note.
- Start with read-only retrieval and safe deterministic tools. Arbitrary code/shell remains subject to the existing P6 isolation and security gates.
- Adopt the more complex asynchronous/CID path only if matched-quality end-to-end measurements beat the simpler DAG/P-ReAct baseline. If the overlap gain is negligible, retain the simpler barriered DAG; do not add a second thought-state/cache/workflow subsystem.

## 7. Sources

- Lu et al., *The Bitter Lesson of Diffusion Language Models for Agentic Workflows*, 2026: https://arxiv.org/abs/2601.12979 ; https://aclanthology.org/2026.acl-long.2036/
- Zhao et al., *DLLM-Searcher: Adapting Diffusion Large Language Model for Search Agents*, 2026: https://arxiv.org/abs/2602.07035
- Zhen et al., *DLLM Agent: See Farther, Run Faster*, 2026: https://arxiv.org/abs/2602.07451
- Cao, *Continuous Interaction Diffusion*, 2026: https://arxiv.org/abs/2608.10438
- Kim et al., *An LLM Compiler for Parallel Function Calling*, ICML 2024: https://proceedings.mlr.press/v235/kim24y.html
- Xu et al., *ReWOO: Decoupling Reasoning from Observations*, 2023: https://arxiv.org/abs/2305.18323
