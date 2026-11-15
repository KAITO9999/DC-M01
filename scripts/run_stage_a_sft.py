"""Run a Stage A SFT job with a process-scoped feature-freeze override."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_CONFIG = ROOT / "configs/experiments/stage_a_code_only_v2.json"
DEFAULT_INIT_CHECKPOINT = ROOT / "learning/jobs/train-20261115-020835-b737456c/checkpoints/dc_m01_tiny.pt"
DEFAULT_RUN_DIR = ROOT / "learning/experiments/stage_a_code_only_v2_adaptive_20261116"


def create_scoped_training_policy(source_path: Path, destination_path: Path) -> Path:
    """Copy the host freeze policy and enable only the two gates required for SFT."""
    from src.foundations.runtime.feature_freeze import (
        FeatureFreezeController,
        FeatureFrozenError,
    )

    source_path = source_path.expanduser().resolve()
    destination_path = destination_path.expanduser().resolve()
    if source_path == destination_path:
        raise ValueError("scoped feature-freeze policy must not overwrite the host policy")
    state = json.loads(source_path.read_text(encoding="utf-8"))
    if state.get("global_frozen") is True:
        raise FeatureFrozenError("model training is blocked by the global freeze")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, destination_path)
    controller = FeatureFreezeController(destination_path)
    try:
        controller.set_frozen(
            "model.student_training",
            False,
            reason="Scoped user authorization for this Stage A SFT process only.",
            actor="host",
        )
        controller.set_frozen(
            "model.weight_mutation",
            False,
            reason="Scoped user authorization for candidate weight updates in this SFT process only.",
            actor="host",
        )
    except BaseException:
        destination_path.unlink(missing_ok=True)
        raise
    return destination_path


def run_training(
    *,
    config_path: Path,
    init_checkpoint: Path,
    checkpoint_dir: Path,
    logs_dir: Path,
    freeze_config_path: Path,
    epochs: int | None = None,
    runner=subprocess.run,
) -> int:
    config_path = config_path.expanduser().resolve()
    init_checkpoint = init_checkpoint.expanduser().resolve()
    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    logs_dir = logs_dir.expanduser().resolve()
    freeze_config_path = freeze_config_path.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not init_checkpoint.is_file():
        raise FileNotFoundError(init_checkpoint)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(
        prefix=".feature-freeze-sft-",
        suffix=".json",
        dir=checkpoint_dir.parent,
    )
    os.close(fd)
    temporary_policy = Path(temporary_name)
    try:
        create_scoped_training_policy(freeze_config_path, temporary_policy)
        env = os.environ.copy()
        env["DCM01_FEATURE_FREEZE_PATH"] = str(temporary_policy)
        command = [
            sys.executable,
            str(ROOT / "src/ai/native/train_sft.py"),
            "--config",
            str(config_path),
            "--init-checkpoint",
            str(init_checkpoint),
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--logs-dir",
            str(logs_dir),
        ]
        if epochs is not None:
            command.extend(["--epochs", str(epochs)])
        print(
            "Scoped training authorization active; student promotion remains frozen.",
            flush=True,
        )
        result = runner(command, cwd=ROOT, env=env, check=False)
        return int(result.returncode)
    finally:
        temporary_policy.unlink(missing_ok=True)
        Path(f"{temporary_policy}.lock").unlink(missing_ok=True)
        temporary_policy.with_suffix(temporary_policy.suffix + ".lock").unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_INIT_CHECKPOINT)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_RUN_DIR / "checkpoints")
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_RUN_DIR / "logs")
    parser.add_argument("--freeze-config", type=Path, default=ROOT / "configs/feature_freeze.json")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(argv)
    return run_training(
        config_path=args.config,
        init_checkpoint=args.init_checkpoint,
        checkpoint_dir=args.checkpoint_dir,
        logs_dir=args.logs_dir,
        freeze_config_path=args.freeze_config,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    raise SystemExit(main())
