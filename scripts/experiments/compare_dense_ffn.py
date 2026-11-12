"""Parameter-budget-matched dense FFN control for the latent-MoE smoke test."""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.native import train_sft
from src.ai.native.model import PAD_ID, TinyCharGRU

SEEDS = (17, 42, 73)
EPOCHS = 8
BATCH_SIZE = 2
EXPECTED_PARAMETERS = 87_966


class DenseBudgetTinyCharGRU(TinyCharGRU):
    """One dense residual FFN with approximately the same parameter budget."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        attention_io_mode: bool = False,
        latent_moe_enabled: bool = False,
        expert_count: int = 4,
        expert_top_k: int = 2,
    ) -> None:
        if latent_moe_enabled:
            raise ValueError("dense control cannot enable latent MoE")
        super().__init__(
            vocab_size,
            embedding_dim,
            hidden_dim,
            attention_io_mode=attention_io_mode,
            latent_moe_enabled=False,
            expert_count=expert_count,
            expert_top_k=expert_top_k,
        )
        self.dense_control = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 8 + 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 8 + 4, hidden_dim),
        )
        actual = sum(parameter.numel() for parameter in self.parameters())
        if actual != EXPECTED_PARAMETERS:
            raise RuntimeError(
                f"dense control parameter count changed: {actual} != {EXPECTED_PARAMETERS}"
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        context_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        states = self.encode_inputs(input_ids)
        valid = input_ids.ne(PAD_ID).unsqueeze(-1).to(states.dtype)
        states = states + self.dense_control(states) * valid
        self.last_auxiliary_loss = None
        self.last_expert_stats = None
        return self.decode_outputs(states, context_weights=context_weights)


def main() -> None:
    train_path = ROOT / "data/train_random_holdout.jsonl"
    valid_path = ROOT / "data/valid_random_holdout.jsonl"
    if not train_path.is_file() or not valid_path.is_file():
        raise FileNotFoundError("fixed 80/20 train/validation split is missing")

    runs: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="dcm01-dense-ffn-control-") as tmp:
        base = Path(tmp)
        for seed in SEEDS:
            config_path = base / f"config-{seed}.json"
            run_dir = base / f"seed-{seed}"
            config = {
                "experiment_name": f"paired-{seed}-dense-ffn-budget-matched",
                "seed": seed,
                "embedding_dim": 32,
                "hidden_dim": 64,
                "batch_size": BATCH_SIZE,
                "learning_rate": 0.003,
                "train_data": str(train_path),
                "valid_data": str(valid_path),
                "attention_io_mode": True,
                "elite_snapshot_capacity": 2,
                "rl_steps": 0,
                "qat": {"enabled": False},
                "evidence_weighting": {"enabled": False},
                "external_evaluation": {"enabled": False},
                "latent_moe": {"enabled": False},
            }
            config_path.write_text(json.dumps(config), encoding="utf-8")
            argv = [
                "train_sft.py",
                "--config",
                str(config_path),
                "--epochs",
                str(EPOCHS),
                "--batch-size",
                str(BATCH_SIZE),
                "--seed",
                str(seed),
                "--rl-steps",
                "0",
                "--checkpoint-dir",
                str(run_dir / "checkpoints"),
                "--logs-dir",
                str(run_dir / "logs"),
            ]
            output = io.StringIO()
            started = time.perf_counter()
            with (
                patch.object(train_sft, "TinyCharGRU", DenseBudgetTinyCharGRU),
                patch.object(train_sft.sys, "argv", argv),
                contextlib.redirect_stdout(output),
            ):
                train_sft.main()
            elapsed = time.perf_counter() - started
            history_path = run_dir / "logs/train_history.jsonl"
            history = [
                json.loads(line)
                for line in history_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            if len(history) != EPOCHS:
                raise RuntimeError(f"seed={seed}: incomplete history")
            last = history[-1]
            runs.append(
                {
                    "seed": seed,
                    "mode": "dense_ffn_parameter_matched",
                    "enabled": False,
                    "hidden_dim": 64,
                    "dense_expansion_width": 516,
                    "parameter_count": EXPECTED_PARAMETERS,
                    "elapsed_seconds": round(elapsed, 4),
                    "epochs": EPOCHS,
                    "optimizer_steps": math.ceil(80 / BATCH_SIZE) * EPOCHS,
                    "final_train_loss": last["train_loss"],
                    "final_valid_loss": last["valid_loss"],
                    "final_valid_exact_matches": last["valid_exact_matches"],
                    "valid_examples": last["valid_examples"],
                    "dataset_fingerprint": last["dataset_fingerprint"],
                }
            )

    report_path = ROOT / "reports/experiments/latent_moe_paired_2026-11-06.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_fingerprint = report["dataset"]["fingerprint"]
    if any(run["dataset_fingerprint"] != expected_fingerprint for run in runs):
        raise RuntimeError("dataset fingerprint mismatch")

    report["dense_ffn_parameter_matched_control"] = runs
    report["dense_ffn_parameter_matched_comparison"] = []
    for seed in SEEDS:
        dense = next(run for run in runs if run["seed"] == seed)
        moe = next(
            run for run in report["runs"] if run["seed"] == seed and run["enabled"]
        )
        report["dense_ffn_parameter_matched_comparison"].append(
            {
                "seed": seed,
                "dense_parameters": dense["parameter_count"],
                "moe_parameters": moe["parameter_count"],
                "parameter_difference": dense["parameter_count"]
                - moe["parameter_count"],
                "dense_valid_loss": dense["final_valid_loss"],
                "moe_valid_loss": moe["final_valid_loss"],
                "dense_exact": dense["final_valid_exact_matches"],
                "moe_exact": moe["final_valid_exact_matches"],
                "dense_seconds": dense["elapsed_seconds"],
                "moe_seconds": moe["elapsed_seconds"],
            }
        )
    caveat = (
        "A benchmark-only dense residual FFN matched the latent-MoE parameter "
        "budget within 68 parameters. It applies one wide FFN to every valid "
        "token, so compute is not matched: this is a capacity-matched control, "
        "not a FLOP-matched one."
    )
    if caveat not in report["interpretation_limits"]:
        report["interpretation_limits"].append(caveat)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("DENSE_FFN_CONTROL=" + json.dumps(runs, ensure_ascii=False))
    print(
        "MATCHED="
        + json.dumps(
            report["dense_ffn_parameter_matched_comparison"],
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
