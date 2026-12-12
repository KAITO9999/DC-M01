# UTF-8 Recovery and Memory-Layout Reasoning

Date: 2026-11-05

## Summary

This change adds strict generated-output decoding with a single bounded model repair attempt, and a staged symbolic reasoning path whose result is affected by the actual logical placement of fact cells inside MemoryComputeSpace.

The implementation remains a software-level logical memory system. The Python interpreter still runs on the CPU; no claim is made that ordinary phone DRAM performs computation by itself or that OS-managed physical RAM pages are relocated.

## UTF-8 output validation

src/external_llm.py now captures subprocess output as bytes (text=False) and validates the generated payload strictly.

Handling policy:

1. Valid UTF-8 is accepted unchanged (encoding_status=valid_utf8).
2. A BOM-marked UTF-16 stream is deterministically transcoded to Unicode (transcoded_utf16_bom). No model retry is needed.
3. Other malformed byte sequences are not guessed or replaced with U+FFFD. A literal U+FFFD already present in an otherwise valid UTF-8 string is also treated as a prior replacement marker. The byte offset, decoder reason, output size, and nearby bytes in hexadecimal are recorded.
4. The same model receives one repair prompt containing the original request, valid prefix if available, malformed byte diagnostics, and a PENALTY: 1.0 format violation instruction.
5. The regenerated answer is decoded strictly. If it is still invalid or empty, inference fails closed with utf8_repair_failed.

The penalty is prompt-level negative feedback for this generation, not a gradient update, training event, persistent weight penalty, or guaranteed model obedience. Unknown source encodings are deliberately not guessed because a wrong conversion could silently change meaning.

Encoding status and repair metadata are propagated through direct inference, backend probes, memory-reasoning results, AI dialogue turns, and event records.

A live CPU run of SmolLM2-360M-Instruct-iq4_nl.gguf with a Japanese prompt completed in 3,817.017 ms. It returned encoding_status=valid_utf8, encoding_repair_attempted=false, and passed a UTF-8 encode/decode round trip. This verifies the normal output path, not the semantic quality of the model's Japanese answer. Malformed-output recovery, literal U+FFFD detection, and BOM transcoding are unit-tested with controlled byte fixtures; an actual corrupt generation from the model was not induced.

## Logical memory layout and staged inference

New operations in src/memory_compute.py:

- repack_region: atomically changes the positions of all occupied cells in one writable logical region. The placement must cover every cell, and cell IDs and coordinates must be unique. Invalid plans fail without committing partial changes.
- path_search: reads cells in spatial order up to a strict read budget, parses the stored subject/relation/object triples, and searches for a path inside the memory interpreter.
- verify_path: independently checks region membership, edge continuity, relation equality, and the final target inside the interpreter.

CPUExecutor creation is now lazy. Memory-only instructions do not instantiate the numeric CPU executor. They still execute through the Python interpreter on the CPU.

src/memory_layout_reasoner.py now enforces this sequence:

1. ingest — validate and seed the same original facts.
2. layout — atomically repack those existing cells using a query-specific placement plan.
3. scan — read at most the configured fact budget.
4. associate — search for a candidate path inside the memory interpreter.
5. verify — independently verify the candidate path inside the memory interpreter.
6. conclude — emit supported, not_proven, or unknown.

unknown is used when the scan budget was exhausted before all facts could be checked and no proof was found. It is not silently converted to false.

Nine placement profiles are available: input_order, reverse_order, source_chain, target_chain, relation_grouped, high_degree_first, rare_relation_first, bidirectional_chain, and conflict_adjacent. The original four profiles remain the default for the CLI benchmark and Python compare/benchmark functions so historical results remain directly comparable; callers may explicitly pass one through nine unique layouts. The dashboard exposes single-layout execution, adaptive reasoning, all-nine-layout comparison, and a nine-layout permutation benchmark. Results are written into the trial stream as memory_layout_reasoning events.

### Controlled 12-case result

Command:

python scripts/benchmark_memory_layout.py --read-budget 3

All profiles receive the same labelled cases and the same read budget of three facts. The case pack contains eight positive chain cases with distractors and four negative cases with no valid chain.

| Layout | Correct | Accuracy | Delta vs input order | Abstentions | Mean cells moved |
|---|---:|---:|---:|---:|---:|
| input_order | 7/12 | 58.3% | baseline | 5 | 0.00 |
| source_chain | 12/12 | 100% | +41.7 pp | 0 | 2.17 |
| target_chain | 12/12 | 100% | +41.7 pp | 0 | 2.17 |
| reverse_order | 6/12 | 50.0% | -8.3 pp | 6 | 4.67 |

The source- and target-chain layouts improved this constrained symbolic task because the three relevant facts were moved into the first three readable slots. Reverse order made the result worse on this case pack. This demonstrates both positive and negative effects of memory placement.

This is not an evaluation of open-ended natural-language model reasoning. Inputs are already structured triples and the query is structured; no language parser or LLM is called. The benchmark therefore isolates layout effects rather than measuring end-to-end language understanding. Its dataset is small and synthetic, so the percentages must not be generalized to other task families.

### Nine-layout benchmark on the existing 12-case fixture

The existing labelled synthetic fixture was replayed with the same three-fact read budget across all nine layouts. This is an expanded replay of the same 12 cases, not a new independent validation set.

| Layout | Correct | Accuracy | Abstentions | Mean cells moved |
|---|---:|---:|---:|---:|
| conflict_adjacent | 12/12 | 100.0% | 0 | 2.25 |
| source_chain | 12/12 | 100.0% | 0 | 2.17 |
| high_degree_first | 12/12 | 100.0% | 0 | 2.75 |
| target_chain | 12/12 | 100.0% | 0 | 2.17 |
| bidirectional_chain | 12/12 | 100.0% | 0 | 2.50 |
| input_order | 7/12 | 58.3% | 5 | 0.00 |
| relation_grouped | 7/12 | 58.3% | 5 | 0.00 |
| rare_relation_first | 7/12 | 58.3% | 5 | 0.00 |
| reverse_order | 6/12 | 50.0% | 6 | 4.67 |

This replay indicates that some new orderings can match the best existing ordering on this fixture, while others do not improve it. The benchmark does not prove that the new heuristics generalize; use a held-out task mix and repeated seeds before learning ranking weights from these outcomes.

## Resource boundary and limitations

- Model calls: 0 for layout reasoning and the layout benchmark.
- Numeric backend calls: 0.
- GPU/NPU dispatches: 0.
- CPUExecutor: not instantiated on the memory-only path.
- Python control logic and the memory interpreter still consume CPU time.
- Cell coordinates are application-level virtual positions in a Python-managed structure. This does not move physical DRAM pages, use hardware near-memory compute, or bypass the CPU memory subsystem.
- The runtime, not the 360M model, currently chooses the placement profile. A model-emitted action protocol is not connected to this reasoner.
- The staged controller constrains the symbolic reasoning procedure and its proof gates. It does not force or inspect the model's hidden chain-of-thought.
- Natural-language-to-triple parsing, richer relations, multi-hop rule families beyond simple edge paths, adversarial contradictory facts, and larger-scale memory benchmarks remain future work.

## Verification

- python -m unittest discover -s tests -q: 557 tests passed, 1 skipped (CUDA-only test unavailable in this environment).
- ruff check .: passed.
- python -m compileall -q src tests scripts: passed.
- Dashboard inline JavaScript node --check: passed.
- Benchmark replay script: passed; zero model/numeric-backend/accelerator calls.
- Live 360M CPU inference with Japanese input: passed strict UTF-8 validation.
- Browser visual interaction was not run; dashboard changes were checked by JavaScript syntax and API/control tests.
- Python emitted a non-blocking Python 3.14 multiprocessing fork deprecation warning during the full test suite.


## Adaptive reasoning controller and variable layout budget (2026-11-05)

`src/adaptive_reasoning_controller.py` adds a bounded Plan → Execute → Observe → Evaluate loop over the symbolic memory reasoner. This is a runtime controller over structured subject/relation/object facts; it is not an LLM-generated chain-of-thought or an autonomous action decoder.

### Candidate pool

`MemoryLayoutReasoner.recommend_layouts()` keeps three baseline strategies first (`input_order`, `source_chain`, `target_chain`) and ranks five feature-based strategies (`relation_grouped`, `high_degree_first`, `rare_relation_first`, `bidirectional_chain`, `conflict_adjacent`). `reverse_order` is retained as a final counter-order baseline. The features are measured from the current fact set and query. Scores are deterministic ranking heuristics in [0, 1], not learned probabilities or estimates of truth.

### Budget policy

- Normal operation starts with four candidates by default and may expand to at most five. Callers may configure an initial/maximum budget from three through five.
- Diagnostic mode must be explicitly enabled with `failure_analysis=True` before budgets seven through nine are accepted. This unlocks the remaining alternatives for difficult or repeated failures; it does not force all nine to run if a verified result is found earlier.
- If any current attempt is `unknown` because the scan is incomplete, the controller increases the read budget first (bounded doubling) and re-evaluates the active strategies. It does not add a layout merely to compensate for not having read enough facts.
- If a complete scan does not produce a verified proof, the controller adds one candidate at a time. A strategy already tested at the same read budget is not redundantly rerun.
- The run stops immediately when `MemoryComputeSpace.verify_path` accepts the candidate. Otherwise it returns a bounded trace and a failure diagnosis.

`failure_diagnosis` distinguishes `incomplete_scan_or_read_budget_exhausted` from `no_verified_path_in_provided_facts`. A complete negative result applies only to the supplied fact set; it is not a claim that the proposition is false in the world. The diagnosis recommends relevant existing Curiosity actions (such as `identify_unknowns`, `inspect_failure`, and `design_discriminating_test`) but does not automatically execute them or repair the facts.

### API and dashboard

The dashboard control action `memory_layout_adaptive` exposes the controller. The memory-layout panel now includes the initial candidate count, maximum candidate count, maximum read budget, and explicit diagnostic-mode checkbox. Comparison and benchmark controls can send all nine layouts. The API rejects a request for more than five candidates unless diagnostic mode is enabled. Direct Python usage:

```python
from src.adaptive_reasoning_controller import AdaptiveReasoningController

controller = AdaptiveReasoningController()
normal = controller.run(facts, query, read_budget=3)  # default 4, maximum 5
failure_review = controller.run(
    facts, query, read_budget=3, failure_analysis=True  # maximum 9
)
```

### Integration boundary and next steps

This controller is currently a standalone structured-reasoning capability. It is not yet called from `PersistentAgentRuntime`, is not connected to TinyCharGRU output parsing, and does not convert natural language into triples. The existing CuriosityController, SpecialistMemoryStore/VirtualMoERouter, SelfReflectionController, and self-improvement/rollback components were inspected and deliberately not duplicated. A future integration should feed verified trajectories back into strategy ordering, and should keep unverified `unknown`/`not_proven` observations separate from validated positive learning signals.

The nine candidate policies are a one-level strategy search, not a complete Tree/Graph of Thoughts implementation: there is no multi-step branch expansion, learned node evaluator, Monte Carlo tree search, or thought-graph merge. Those mechanisms remain separate follow-up candidates and require their own compute budget and evaluation suite.

The reasoning path still uses Python control logic and the logical memory interpreter on CPU. It makes no LLM, numeric-backend, GPU, or NPU calls and does not relocate physical DRAM pages.
