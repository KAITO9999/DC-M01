# Problem weighting, virtual specialists, and memory codec experiments

Date: 2026-11-01  
Status: experimental runtime layer; no model checkpoint was modified.

## Intent and integration boundary

This layer turns problem solving into an explicit runtime loop:

1. Assess the problem's importance and the effort needed separately.
2. Select a dynamic Top-K set of specialist strategies.
3. Retrieve similar cases from specialist memory in parallel.
4. Execute a bounded tool path or continue with the existing model.
5. Save the problem and resolution as a new case when a resolution is available.
6. Select or reselect a lossy retrieval-sketch codec while preserving the original problem and resolution text exactly.

The current implementation is a heuristic/strategy-and-memory router. It is **not a bank of separately trained neural experts**, and it does not establish that TinyCharGRU can autonomously solve unknown problems.

## Problem weighting

The assess_problem() function returns distinct priority_score and effort_score values.

Priority uses these heuristic inputs:

- Consequence: 0.40
- Urgency: 0.25
- Novelty: 0.15
- Model uncertainty: 0.10
- Text-derived complexity: 0.10

Effort uses:

- Complexity: 0.27
- Uncertainty: 0.31
- Novelty: 0.27
- Recent failure count: 0.10
- Consequence: 0.05

Consequence and urgency are caller-supplied inputs, not objectively inferred facts. If prior-memory similarity is available, novelty is its inverse. Otherwise a deterministic character-feature heuristic supplies a provisional novelty estimate. The returned metadata states that these are heuristics, not calibrated probabilities.

Effort controls a 1–4 parallel retrieval budget. Unknown-and-uncertain problems are given additional retrieval capacity. Consequence/urgency and uncertainty/failure history increase the verification-pass estimate. These are planning decisions, not a claim that model inference itself has become concurrent.

## Virtual specialist routing

The current specialist set is:

- calculation
- logic
- decomposition
- memory
- verification

VirtualMoERouter scores each specialist using problem-pattern matches, uncertainty/complexity/novelty adjustments, and a small persisted reward adjustment. It selects Top-K according to the effort budget.

prepare_parallel() runs each selected specialist's first-pass adapter plus its specialist-memory query with a bounded thread pool (maximum four workers). The adapters currently extract arithmetic candidates, logical-condition markers, decomposed subproblems, memory-search requests, and verification checklists. Result ordering remains deterministic. It intentionally does not run multiple calls against the same TinyCharGRU weights. Reward adjustments are accepted only for outcomes explicitly marked verified by the trusted caller.

These first-pass adapters are deterministic runtime strategies, not independent trained neural models. This is a virtual MoE prototype: dynamic strategy and memory routing, not neural MoE sparse expert-weight dispatch.

## Specialist memory and adaptive compression

SpecialistMemoryStore appends JSONL records under memory/problem_specialists.jsonl.

Each record keeps:
- Original problem text, exact, with SHA-256 integrity.
- Optional resolution text, exact, with a separate SHA-256.
- Task family, specialist tags, importance, priority, verification state, and outcome metadata.
- A compressed retrieval sketch separate from the original text.

The current retrieval sketch uses deterministic hashed character n-grams. It is an inexpensive baseline and not a semantic embedding model; paraphrase-level recall must be measured before treating it as semantic memory.

### Automatic codec policy

codec="auto" evaluates each routine problem sketch against both lossy candidates:

- DCM01_TQ4_PROXY_V1: existing symmetric 4-bit project proxy.
- DCM01_IQ4_NL_INSPIRED_V1: custom 16-entry non-uniform codebook based on IQ4_NL reference values.

A lossy candidate is eligible only when its per-record cosine similarity is at least 0.97 and relative L2 error is no more than 0.18. Among eligible candidates, the policy minimizes a quality score that combines relative error and cosine loss; serialized payload size breaks a tie. If neither passes, the sketch stays FP32.

Verified records, records with importance at least 0.80, or priority at least 0.85 remain FP32 under automatic selection. Explicit codec requests are also supported.

recompress(id, codec="auto") re-evaluates an existing sketch, verifies the original text hash, atomically rewrites the JSONL file, retains a short codec-change history, and does not rewrite the original problem or resolution. Explicit lossy recompression is refused if it violates the same quality guard.

**Format naming boundary:** DCM01_TQ4_PROXY_V1 is not GGUF TQ4. DCM01_IQ4_NL_INSPIRED_V1 borrows a codebook design but does not implement the GGUF/llama.cpp block layout and is not GGUF-compatible. These labels must not be shortened to imply native format compatibility.

## Codec information benchmark

src/memory_codec_benchmark compares TQ4 proxy, IQ4_NL-inspired, and FP32 reference on deterministic clustered synthetic memory vectors. It reports:

- Relative and maximum L2 reconstruction error.
- Mean/minimum cosine similarity.
- Sign retention.
- Spearman correlation of importance ranking.
- Retrieval Top-K recall.
- Recall of the highest-importance records.
- Actual serialized JSON bytes, raw packed payload bytes, scale storage estimate, and per-value bit estimates.

Original text is stored outside these sketches and is not quantized by this benchmark. A strong result on synthetic vectors is not sufficient evidence of language-level semantic retention. A held-out set of real problem/resolution memories remains required before changing the default for any broader memory class.


### Current deterministic run

Command: seed 17, 32 records, 64 dimensions, Top-5.

| Metric | TQ4 proxy | IQ4_NL-inspired | FP32 |
|---|---:|---:|---:|
| Relative L2 error | 0.10293 | **0.08887** | 0 |
| Mean cosine similarity | 0.99489 | **0.99620** | 1 |
| Sign retention | 0.84082 | **0.96729** | 1 |
| Importance Spearman | **0.99126** | 0.98131 | 1 |
| Retrieval Top-5 recall | 0.90 | **0.95** | 1 |
| Top-importance recall* | **0.80** | 0.60 | 1 |
| Raw packed payload | 1,300 B | **1,170 B** | 8,320 B |
| Raw effective bits/value | 5.00 | **4.50** | 32.00 |
| Serialized JSON size | 3,276 B | **2,302 B** | 41,309 B |

*Top-importance recall is a deliberately separate stress test in which the synthetic importance vector is also quantized. In the specialist memory store, each record's importance scalar and priority metadata remain exact JSON values and are not part of the compressed sketch, so this vector-ranking loss is not applied to the current store ordering. It nevertheless shows why a single average reconstruction score is not enough when future designs compress importance vectors.*

The result is mixed rather than a universal IQ4 win: IQ4-inspired improves geometric reconstruction and retrieval recall with a smaller payload in this synthetic run, but the simulated importance-vector ranking is weaker than TQ4 proxy. The automatic per-record store policy currently quantizes only the retrieval sketch; exact importance/priority fields are preserved separately. These measurements must not be presented as language-level semantic preservation.

Run:

~~~sh
python -m src.problem_solving codec-benchmark --records 32 --dimensions 64 --top-k 5 --seed 17
~~~

Report: reports/memory_codec_benchmark_latest.json.

## Character-by-character calculator input

CalculatorCharacterReader is the first input-protocol scaffold for the requested “read visible characters, then type them into the calculator” path.

It:
1. Receives visible problem text.
2. Extracts one unambiguous arithmetic expression.
3. Copies that expression one character at a time into a calculator-input buffer.
4. Records sequence and original source positions.
5. Verifies that the concatenated input equals the selected expression.
6. Executes it through the existing AST-whitelisted safe_calculate() implementation.

If multiple valid expressions are present, it stops as ambiguous instead of silently choosing one.

This is currently a deterministic text scanner, **not visual OCR and not a TinyCharGRU-generated sequence of keystrokes**. The exact trace is available for the later action-token/SFT path. The benchmark reports tool-path correctness separately from the frozen model's direct answer accuracy.

## Random arithmetic benchmark

The new generator uses a deterministic seed and generates unique arithmetic cases across precedence, parentheses, exact division, and mixed operations.

Run:

~~~sh
python -m src.problem_solving random-benchmark --cases 24 --seed 17
~~~

It measures:
- Frozen TinyCharGRU direct exact-match.
- Unknown-character count for the model prompt.
- Character-reader reconstruction success.
- Safe calculator exact-match.
- Problem priority/effort and selected specialists.
- Checkpoint hashes before and after.

The calculator result is a trusted tool result, not a model-only answer. No training or checkpoint update occurs.

Report: reports/problem_random_benchmark_latest.json.

## Dashboard

Start from the project root:

~~~sh
./DC-M-html
# or
npx DC-M -html
~~~

Open http://127.0.0.1:8878/.

The dashboard includes runtime start/stop, the fixed legacy suite, random arithmetic benchmark, problem assessment/virtual specialist retrieval, resolution-to-memory commit, character-input calculator trace, forced calculator observation, costed session history, specialist memory list/recompression, and the codec laboratory.

The API is loopback-only, accepts JSON for control requests, rejects cross-origin requests, and exposes only fixed allow-listed actions. It does not provide arbitrary shell execution.

## Verification and limits

- Unit coverage exercises problem weighting, invalid inputs, Top-K routing, bounded parallel specialist adapters and memory retrieval, verified-only router updates, exact text/resolution retention, auto codec choice, quality-guarded recompression, calculator character trace/action-example creation, deterministic random generation, codec metrics, and dashboard allow-list controls.
- The dashboard API random benchmark ran 24 cases: direct TinyCharGRU exact-match 0/24, character input reconstruction 24/24, safe calculator exact result 24/24. This measures the tool pathway, not learned arithmetic.
- Final full test suite: python -m unittest discover -s tests -v completed with 380 tests passing and one CUDA-dependent skip. Python compilation, embedded dashboard JavaScript syntax, and Node CLI syntax checks also passed.
- The main checkpoint checkpoints/dc_m01_tiny.pt must retain its original SHA-256.
- No model training, tokenizer migration, action decoder, visual OCR, learned neural MoE, or autonomous tool selection is included in this phase.
- Current specialist matching is a character-feature baseline. Its main weakness is semantic paraphrase recall; a language embedding/reranker must be evaluated on a held-out set before this memory layer can be called semantic specialist memory.
- Specialist adapters perform structured first-pass extraction, not model-generated proofs or fully autonomous solution search. The current uncertainty estimate is supplied by the caller/UI; consequence and urgency are also explicit inputs rather than model-calibrated predictions.
