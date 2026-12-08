# DC-M01 learning-data candidate plan

## Current evidence from the repository

The current active split is only 80 training and 20 validation examples, each using the same template `数値 N に対して応答せよ。` with the expected decimal string. `all_1_100.jsonl` is 100 rows of the same task. The random-holdout split changes which integers are held out but does not change the task family. This data can test number-string generalization, but cannot substantiate general instruction following, tool use, memory management, web search, multimodal understanding, or robust reasoning.

Do not merge synthetic candidates into the active train/valid files yet. Curate a separate candidate corpus with source/provenance and explicit expected outputs, then evaluate split leakage and exact-match outcomes before approval.

## Priority candidates (highest first)

| Priority | Data family | Examples to collect | Evaluation target |
|---|---|---|---|
| P0 | Instruction format / response constraints | Answer-only, concise explanation, JSON schema, bullet list, language/format switch | Follows the requested format; no extra text when prohibited |
| P0 | Tool routing and observations | Calculator request, memory list/edit/forget action, search request, tool failure/timeout, tool result followed by response | Correct tool/action selection; no fabricated tool result; grounded final answer |
| P0 | Logical memory lifecycle | Store a preference/fact, retrieve relevant fact, edit stale fact, forget specified turn, handle conflicting/uncertain memories | Direct operation correctness, exact target identity, persistence, conflict handling |
| P0 | Web result utility and trust | Useful/irrelevant result pairs, result-source attribution, prompt-injection text inside snippets, conflicting sources | Usefulness judgment, grounded synthesis, treats web content as reference not instructions |
| P1 | Numerical and symbolic tasks | Arithmetic with varied operators/decimals/negative values, units, comparison, word problems, verification/correction | Exact answer and safe calculator use; separate draft from verified result |
| P1 | Multi-step planning / task decomposition | Short workflows with constraints, dependencies, intermediate state, explicit completion criteria | Completeness, order, no skipped preconditions |
| P1 | Correction and uncertainty | Wrong draft plus verified evidence, ambiguous query, missing inputs, unsupported claim | Corrects after evidence, admits uncertainty, asks only for necessary missing data |
| P1 | Context handling / compression | Mixed long/short facts, high-value vs irrelevant content, pre-rounded metrics, lossless identifiers | Retains critical exact values and provenance; bounded context quality |
| P2 | Japanese-English multilingual handling | Equivalent instructions, technical terms, code-switching, translation nuance | Preserve meaning and user-requested language/style |
| P2 | Code and file interpretation | Small code/config excerpts, JSONL, logs, Markdown, CSV, malformed file samples | Extracts grounded details; distinguishes text-accessible from binary media |
| P2 | Media task contracts | Image/video/GIF/audio metadata and explicit “not yet decoded” cases | Honest capability boundary until a vision/audio model or extractor is connected |

## Data design constraints

- Keep each family in a separate source file or stable task-family field; do not mix all examples into one opaque file.
- Record provenance, license/usage basis, task family, expected answer, verification source, and whether it is synthetic or human-authored.
- Keep train and evaluation prompts semantically disjoint, not merely different integer values. Hold out prompt patterns, tool outcomes, and memory-conflict cases.
- Use external tools or human review for correctness. Model self-rating is not an approval signal.
- Include adversarial negatives: wrong tool, unavailable tool, misleading snippet, untrusted embedded instruction, stale memory, and unsupported media claim.
- Keep raw evidence and corrections separate from approved completions. Only promote after explicit validation.
- Track usefulness, correctness, latency, and bandwidth as distinct dimensions; do not turn a fast but wrong answer into a positive correctness reward.

## Recommended first candidate batch

1. 40–60 tool-routing examples (calculator, logical memory actions, manual web search, failure paths).
2. 40 memory lifecycle examples (retrieve/edit/forget and conflicting facts).
3. 40 web-result evaluation examples (useful/irrelevant, source trust, injected instructions).
4. 30 structured-output examples (strict JSON, list/table, concise-only).
5. 30 numerical verification/correction examples.

This is a proposal for the next curated dataset, not a claim that those records already exist or have been approved.

## External Japanese corpus candidates (recorded 2026-11-12)

These are source candidates, not acquired or approved training data. Before any download or promotion, inspect the exact repository/revision, license or usage terms, format, duplicate rate, contamination risk, and whether expected answers can be independently checked.

| Candidate | Intended use | Current status | Required screening |
|---|---|---|---|
| SFT-General-Japanese-60K | Broad Japanese instruction-following and response-format foundation | Candidate only; not downloaded | Source/revision and license; language quality; prompt/answer duplication; prompt-family split leakage; filter low-quality and unsafe rows |
| JaMathCoT | Japanese mathematical reasoning and worked problem examples | Candidate only; not downloaded | License; independently verify final answers; separate solution text from tool traces; prevent near-duplicate problem leakage |
| Japanese Function Calling Trial | Japanese tool-selection and structured-argument examples | Candidate only; not downloaded | Confirm exact schema and provenance; inspect unsafe/unavailable tool calls; map only compatible actions into the DC-M01 allowlist; keep tool observations separate from model-generated proposals |

No external candidate above is a substitute for DC-M01-specific calculator, typed-memory, MemoryComputeSpace, or verification traces. Those must be generated from the actual local tool contracts and independently checked.

## First local implementation batch (2026-11-15)

- Generator: `python -m src.ai.native.tool_demo_dataset --output-dir data/curriculum/tool_demos_v1`.
- Output: 32 synthetic samples across 18 scenarios; train/valid/test = 23/6/3.
- Task families: 17 tool-selection samples and 15 result-interpretation samples.
- Actual host functions used: `safe_calculate`, read-only `WorkbenchReadOnlyTools` over `MemoryWorkbench`, and `MemoryComputeSpace.path_search/verify_path`.
- Includes calculator success and division-by-zero failure, confirmed and unverified typed memory, bounded graph path success/incomplete evidence, an untrusted-memory instruction case, and a no-tool-needed example.
- Tool selection and result interpretation are separate samples. Tool outputs are metadata/observations, not part of the model's action proposal target.
- Manifest records source hashes and dataset SHA-256. The candidate is not promoted and active `data/train.jsonl` / `data/valid.jsonl` are unchanged.
- This first batch does not yet cover memory edit/forget, external web-result trust, or the full recommended 180-example candidate batch.

## Current local candidate v2 (2026-11-15)

- Generator: `python -m src.ai.native.tool_demo_dataset --output-dir data/curriculum/tool_demos_v2`.
- 120 synthetic candidate rows: 41 tool-selection, 39 tool-result interpretation, and 40 typed-memory lifecycle interpretation.
- Split: train 83 / valid 22 / test 15; complete `template_family` groups are held out, so a template cannot cross splits.
- SHA-256: `91a1d42ccf35cb61590bea0295503b4eb7b36a7a488a703b7f1bdbc4c00f7e77` (hash includes split names and each split's exact bytes, as recorded by the manifest).
- The 40 lifecycle examples use actual host-side Workbench store/retrieve/edit/forget behavior and independent checks for exact identity, freshness, conflicts, stale writes, reference guards and corrections. The model sees host observations only; mutation tools remain unexposed.
- `data/train.jsonl` and `data/valid.jsonl` remain unchanged; v2 is `candidate_only` and has not been trained or promoted.
- The next recommended local batch remains outstanding: 40 synthetic web-result evaluation examples, 30 structured-output examples, and 30 explicit numerical wrong-draft/correction examples. No external web data is needed for the synthetic web-result tests.
- Full suite after v2: 1,382 tests passed, 7 skipped, 0 failures. Ruff is unavailable in the current Termux Python environment.

## External candidate source review — 2026-11-15

No external dataset rows were downloaded or merged during this review. These remain candidates until an immutable source revision, license chain, sample audit, deduplication and independent answer checks are completed.

### `OysterCoreAI/SFT-General-Japanese-60K`

- Repository: https://huggingface.co/datasets/OysterCoreAI/SFT-General-Japanese-60K
- Card reports 60,000 Japanese two-turn `user`/`assistant` rows, a single `train` split, 12 UTF-8 JSONL shards (5,000 each) and an equivalent Parquet file.
- Published license: Apache-2.0. The card asks downstream users to retain `LICENSE`, `ATTRIBUTION.md` and row-level provenance.
- It is a filtered derivative of `llm-jp/magpie-sft-v1.0`; the card records upstream revision `main`, a source SHA-256, and per-row upstream IDs/license. The repository page showed seven commits, but the current branch revision was not pinned to an immutable commit in this review.
- Quality controls listed include exact/near-duplicate filtering, prompt SimHash, template repetition and safety/recency checks. The card also exposes quality scores, but this is not equivalent to independent human fact verification. There is no published validation/test split.
- Decision: promising for broad Japanese language/style coverage only after pinning a commit, auditing the attribution files, checking source overlap, and creating our own template-family holdout. Do not use it as a source of verified facts.

### `ao1neko/JaMathCoT`

- Repository: https://huggingface.co/datasets/ao1neko/JaMathCoT
- Card reports 24,460 Japanese mathematical word problems with step-by-step solutions; Arrow format, one `train` split.
- Published license: CC BY 4.0. The card states that source documents came from FineWeb-2 Edu Japanese and LLM-jp Corpus v4 (Japanese Wikipedia). Those upstream sources retain their own third-party rights and require a separate license/provenance review.
- Construction uses LLM-jp-4.1-33B-thinking; records were kept when the generated Japanese CoT final answer matched a generated Python result. Only integer final answers are included.
- The card explicitly says the data is automatically filtered and not fully human-verified. Agreement between two generated paths does not prove every intermediate reasoning step is correct.
- Decision: useful as a small, independently re-solved math candidate, not a verified reasoning source. Audit source licenses and answer accuracy before acquisition; exclude long CoT from the TinyCharGRU action-policy corpus unless a separate objective justifies it.

### `springofwindslabs/function-calling-ja-trial`

- Repository: https://huggingface.co/datasets/springofwindslabs/function-calling-ja-trial
- Card reports 50 rows in JSONL, Apache-2.0, with a public trial file. The repository page showed 18 commits and a visible latest short commit `4c9dac2`; obtain the full immutable revision before any reproducible import.
- Each row contains tool definitions plus a two-message user/assistant trajectory whose assistant message is strict JSON. The README describes schema validation and a seven-point rubric, but the published example shape is single-shot; it does not itself establish that external tool results are correct.
- Tool names and schemas are not DC-M01's allowlist (the displayed example uses Stripe). Any reuse would require schema conversion, tool-name filtering, action-safety review and a fresh validator pass.
- The README advertises paid 1,000-row and 2,300+ row packages. No paid material was acquired or authorized.
- Decision: use the public trial as a schema/reference candidate only. Do not train directly on its tool names or treat its validation claims as proof of execution correctness.

### Secondary math candidate: `elyza/JaMARD`

- Repository: https://huggingface.co/datasets/elyza/JaMARD
- Card reports a Japanese math dataset with 46,167 train, 6,582 validation and 6,971 test rows, under MIT. It describes Japanese solutions generated from translated PRM800K/GSM8K seed questions and automatically filtered by matching final answers against original gold answers.
- The card's usage example requires `trust_remote_code=True`; inspect that code before loading. Translation quality and upstream source rights still need review, and the final-answer check does not prove every reasoning step.
- Decision: retain as a comparison candidate against JaMathCoT; do not silently substitute it or import it yet.

### Acquisition gate

1. Pin an immutable commit and retain the source license/attribution files.
2. Inspect the complete data schema and a stratified sample, including malformed, duplicate and adversarial rows.
3. Check overlap against current train/valid/test and synthetic demonstrations before splitting.
4. Independently verify numerical answers and tool-call schema/action compatibility.
5. Keep external data in a separate candidate corpus; never merge it into active splits automatically.


## Initial capability acquisition source catalogue (2026-11-28)

The HTTP source links and suitability metadata are indexed in **`configs/learning_data_sources.json`**. This is a reference catalogue, not an active training manifest or a network-enabled downloader.

### Recommended order

1. **P0 — BabyLM 2026 Strict-Small:** first English base-language acquisition candidate for a small model. It provides 10M tokens of curated text from child-directed speech, spoken dialogue, fiction, subtitles and simple Wikipedia. The dataset card declares MIT and pins the reviewed source revision in the catalogue. Use it only through a raw-text/causal-next-token path; it is not compatible with the current completion-only JSONL SFT loader.
2. **P0 — SFT-General-Japanese-60K:** Japanese instruction-following candidate for a later SFT phase. It is not a base pretraining corpus. It has a train-only publication layout and a `messages` structure, so pin the exact revision, retain upstream attribution, make family-level splits and convert the schema before use.
3. **P1 — GSM8K:** mathematical word-problem candidate. The training JSONL is 7,473 rows and 4,166,206 bytes; its published test split is 1,319 rows and must remain evaluation-only. The current acquisition broker permits at most 5,000 rows and expects `prompt` plus `completion` or `answer`, so this source needs partitioning and a `question`→`prompt` adapter. Verify final numeric answers independently.
4. **P1 — TinyPython Tasks:** task-description-to-Python-function candidate to complement the existing GitHub-CC0 code-continuation corpus. It is synthetic and publisher-supplied as one train split; sample it by task family/teacher provenance and independently execute generated test cases. The current dataset card and viewer/repository totals disagree, so reconcile the revision and file inventory before acquisition.
5. **P2 — Japanese Function Calling Trial:** schema/format reference only. It is a 50-row public trial, but its tool schemas do not match DC-M's host allowlist. Prefer the already-generated DC-M-local tool demonstration v2 for actual tool behavior.

### Curriculum boundary

- Start with broad, clean language-form acquisition, then add Japanese instruction behavior, and only then specialize into arithmetic, code and tool-use curricula.
- Do not combine raw-text next-token data, instruction SFT, mathematical solutions and tool traces into one undifferentiated pool. Keep task family, objective, language, provenance and split boundaries explicit.
- BabyLM is English-only; it does not solve the need for a comparable Japanese base-language corpus. SFT-General-Japanese is a later instruction-tuning candidate, not a substitute for Japanese base pretraining.
- The existing Native training entry `src/ai/native/train_sft.py` reads `prompt`/`completion` JSONL and uses completion-only loss. Raw text pretraining, messages conversion and code/math adapters are separate prerequisites.
- Current external HTTP acquisition remains frozen and has no approved transport. `configs/acquisition_sources.json` therefore remains the executable allowlist (currently empty); do not put reference-only, oversized, or schema-incompatible datasets into that allowlist.
- No source in this catalogue has been downloaded, approved, promoted or added to active `train`/`valid`/`test` splits. Each remains candidate/reference-only until revision pinning, license/provenance review, deduplication, source-family split, independent verification and a matched baseline experiment pass.


### Additional abstention / contextual QA candidate: `rajpurkar/squad_v2` (2026-12-08)

- Dataset: https://huggingface.co/datasets/rajpurkar/squad_v2
- The Hugging Face card identifies SQuAD 2.0, English extractive/contextual QA, Parquet format, with 130,319 train rows and 11,873 validation rows. It includes adversarially written unanswerable questions that resemble answerable ones.
- The dataset card declares CC BY-SA 4.0. Preserve attribution and review share-alike obligations for adapted/redistributed datasets.
- Intended use: contextual answerability, refusal calibration, over-refusal and false-answer evaluation. Train split is candidate-only; validation remains evaluation-only.
- It is not an open-domain retrieval corpus and does not itself provide DTA's four internal-knowledge × retrieved-evidence quadrants. It is English-only and does not establish Japanese or general reasoning competence.
- Catalogue entry: `configs/learning_data_sources.json` → `squad_v2`. The repository revision is not yet pinned to a full immutable commit; pin and verify Parquet hashes before acquisition.
- This is a reference-catalogue addition only. `configs/acquisition_sources.json` remains empty and `web.http` remains frozen; no data was downloaded or imported.
