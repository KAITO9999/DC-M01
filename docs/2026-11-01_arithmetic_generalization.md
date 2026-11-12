# 2026-11-01 Arithmetic Generalization Probe

## Purpose
Evaluate the frozen TinyCharGRU checkpoint after the 1–100 numeric echo task, then test arithmetic expressions with the existing calculator recovery path. No training or checkpoint writes are performed.

## Test design
- Prompt transfer: 25 cases, five learned values (7, 42, 68, 89, 100) across five prompt forms. This tests prompt-format transfer, not unseen-number generalization.
- Arithmetic: 12 expressions covering addition, subtraction, multiplication, division, precedence, parentheses, and values above 100.
- Direct prediction is recorded before correction.
- Calculator correction is performed by `SelfReflectionController.solve_numeric`; the controller checks the candidate against its bounded calculator and invokes the calculator on mismatch. TinyCharGRU does not autonomously emit a tool call.
- Unknown-token counts are recorded because the character tokenizer may map arithmetic symbols to UNK.
- The checkpoint SHA-256 is compared before and after.

## First run results
- Prompt transfer: 20/25 (80%).
  - trained template: 5/5
  - without final punctuation: 4/5
  - shortened instruction: 5/5
  - partial instruction: 2/5
  - minimal prompt: 4/5
- Arithmetic direct: 0/12.
- Calculator recovery: 12/12, with 12 calculator calls.
- Checkpoint unchanged: true.
- 37 total cases; elapsed 0.163 s.
- Arithmetic prompt unknown-character rate: 6.48%.

## Interpretation limits
The 80% transfer result reuses learned values and tests changed prompt forms only. The 0/12 arithmetic result is confounded by unseen operator symbols being mapped to UNK; it is not a clean estimate of arithmetic reasoning with a fully represented input. The 12/12 tool recovery measures controller-mediated correction, not autonomous model tool selection.

## Files
- Runner: `src/arithmetic_generalization_benchmark.py`
- Dashboard server: `src/benchmark_dashboard.py`
- Dashboard UI: `dashboard/index.html`
- Latest report: `reports/arithmetic_generalization_latest.json`
- Live state: `logs/arithmetic_benchmark_state.json`
- Event stream: `logs/arithmetic_benchmark_events.jsonl`

## Commands
Run a fresh frozen-checkpoint test:
```sh
python -m src.arithmetic_generalization_benchmark
```

Start the local read-only dashboard (already running on port 8878 in the current session):
```sh
python -m src.benchmark_dashboard --port 8878
```

Open `http://127.0.0.1:8878/` on the same device. The page polls the local read-only API every 1.2 seconds.
