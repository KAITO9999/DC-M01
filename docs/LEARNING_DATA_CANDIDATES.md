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
