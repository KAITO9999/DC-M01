# 2026-11-01 Tool-use learning and HTML control plane

## Goal
Add an accessible local dashboard and an auditable path for forced tool demonstrations, while preserving the current checkpoint and separating tool experience collection from actual model training.

## HTML entrypoints
- From the project directory: \`./DC-M-html\`
- Existing Node CLI: \`node cli/dc-m.js -html\`
- npm CLI: \`npx DC-M -html\`
- Dashboard URL: \`http://127.0.0.1:8878/\`

The launcher starts the local-only dashboard server if it is not already reachable and attempts to open the URL with \`termux-open-url\`. The server binds to loopback only.

## Dashboard actions
- Start/stop the persistent DC-M01 runtime through the existing Node CLI.
- Start the frozen-checkpoint arithmetic/prompt-transfer benchmark.
- Force a calculator execution and record the model candidate, tool input/result, model/tokenizer metadata and a pending supervised action target.
- List bounded Markdown history metadata and read one selected session through the cost controller.
- Continue polling benchmark state, progress, accuracy, tool recovery, latency, unknown-token rate and resource headroom.

Only fixed allow-listed actions are exposed. The dashboard API is not a general shell endpoint.

## Forced calculator experience
CLI:
\`npx DC-M tool force calculator "12 + 7"\`
- If no candidate is supplied, the current checkpoint is loaded read-only and asked for a candidate using the existing numeric prompt.
- Calculator is always executed, even if the candidate happens to be correct.
- The verified result is fed back as a second inference prompt in the familiar 「数値 N に対して応答せよ。」 format. The second response, tokenizer coverage and exact-match status are recorded as a post-tool observation.
- Experience is appended to \`memory/tool_experiences.jsonl\` with mode \`forced\`, candidate correctness, tool result, virtual tool cost and a structured pending training target.
- The checkpoint is not updated.
- \`model_observed_tool_result=false\` is intentional: the record is available for later training, but the current TinyCharGRU has not consumed a learned tool protocol and this command does not fine-tune it.

Status:
\`npx DC-M tool status\`

## Costed memory access
CLI:
- \`npx DC-M memory-view list\`
- \`npx DC-M memory-view read SESSION_ID\`
- \`npx DC-M memory-view status\`

Default virtual policy:
- Most recent 8 sessions: free.
- Older uncompressed sessions: 1 credit.
- Gzip-archived sessions: 3 credits.
- Future records explicitly marked quantized: 5 credits.
- Initial virtual balance: 100 credits.

A successful read checks the session content SHA-256 before charging. Failed reads and insufficient-balance attempts do not spend credits. Current Markdown history uses gzip archive compression; it is not presently a quantized-memory format. The quantized tier is a forward-compatible cost category.

The CLI/dashboard memory reader is an exposed, bounded resource API. TinyCharGRU does not yet autonomously issue memory-read actions.

## Current implementation boundary
- Forced tool invocation, post-tool observation inference and experience logging are implemented.
- The experience store creates structured training targets but the training pipeline does not yet consume them.
- Model-generated tool selection is not yet connected. The current character tokenizer maps arithmetic operators to UNK, so action learning needs tokenizer/input protocol work before it can be evaluated fairly.
- No existing model weights are changed by this work.

## Verification
- \`python -m py_compile src/tool_learning.py src/runtime_cli.py src/benchmark_dashboard.py\`
- \`node --check cli/dc-m.js\`
- Inline dashboard JavaScript checked with \`node --check\`.
- Focused unit tests: 22 passed (\`test_tool_learning\`, \`test_self_reflection\`, \`test_markdown_history_cache\`).
- Live local HTTP checks: dashboard HTML, runtime state, memory list, and forced-calculator POST endpoint.
- Dashboard-triggered benchmark completed 37/37 cases; prompt-transfer 20/25 (80%), arithmetic direct 0/12, calculator verified 12/12; checkpoint unchanged.
- Full suite: 354 tests passed, 1 CUDA-dependent skip, 0 failures.
- Ruff: clean on the new tool-learning, dashboard and test modules.
- Dashboard control security smoke: same-origin JSON POST accepted; cross-origin POST rejected (403); non-JSON POST rejected (415).
