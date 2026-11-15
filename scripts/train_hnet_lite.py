"""Train an isolated CPU H-Net-Lite byte-model candidate for DC-M01."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.native.hnet_lite import HNetLite, build_training_example, collate_examples
from src.ai.native.model import ByteTokenizer
from src.foundations.execution.cpu_core_policy import plan_cpu_core_policy
from src.foundations.execution.resource_pressure import read_resource_pressure


class TrainingSafetyStop(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"dataset row must be an object at {path}:{line_no}")
            rows.append(row)
    if not rows:
        raise ValueError(f"dataset is empty: {path}")
    return rows


def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("experiment config must be a JSON object")
    allowed = {
        "experiment_name", "seed", "model", "optimizer", "batch_size",
        "epochs", "max_sequence_tokens", "train_data", "valid_data",
        "output_dir", "cpu_threads", "cpu_core_allocation_ratio",
        "cpu_core_distribution_ratio", "log_interval", "boundary_auxiliary_weight",
    }
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"unknown H-Net-Lite config keys: {sorted(unknown)}")
    return value


def resolve_path(raw: str, *, base: Path = ROOT) -> Path:
    path = Path(raw).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def prepare_rows(
    rows: list[dict[str, Any]],
    tokenizer: ByteTokenizer,
    *,
    max_sequence_tokens: int,
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    examples: list[dict[str, list[int]]] = []
    truncated = 0
    omitted = 0
    for index, row in enumerate(rows):
        try:
            example = build_training_example(row, tokenizer)
        except (TypeError, ValueError):
            omitted += 1
            continue
        length = len(example["input_ids"])
        if length > max_sequence_tokens:
            # Keep the complete target whenever possible and trim only old prompt
            # bytes. If the completion itself is too long, retain its final bytes.
            completion_length = len(tokenizer.encode(str(row["completion"]))) + 1
            if completion_length >= max_sequence_tokens:
                prompt_room = 0
                completion_ids = tokenizer.encode(str(row["completion"]))[-(max_sequence_tokens - 1):]
                sequence = [*completion_ids, 1]
                example = {
                    "input_ids": sequence[:-1],
                    "targets": sequence[1:],
                    "loss_mask": [True] * (len(sequence) - 1),
                }
            else:
                prompt_room = max_sequence_tokens - completion_length
                original_prompt_length = len(tokenizer.encode(str(row["prompt"])))
                trim = max(0, original_prompt_length - prompt_room)
                example["input_ids"] = example["input_ids"][trim:]
                example["targets"] = example["targets"][trim:]
                example["loss_mask"] = example["loss_mask"][trim:]
            truncated += 1
        if not example["input_ids"] or not any(example["loss_mask"]):
            omitted += 1
            continue
        examples.append(example)
    if not examples:
        raise ValueError("no usable completion-supervised examples remain")
    return examples, {"source_rows": len(rows), "usable_rows": len(examples),
                      "truncated_rows": truncated, "omitted_rows": omitted}


def _process_thread_ids() -> list[int]:
    task_root = Path("/proc/self/task")
    try:
        return [int(entry.name) for entry in task_root.iterdir() if entry.name.isdigit()]
    except OSError:
        return [os.getpid()]


def _set_process_thread_affinity(cpus: tuple[int, ...]) -> tuple[int, str | None]:
    if not hasattr(os, "sched_setaffinity"):
        return 0, "sched_setaffinity is unavailable"
    applied = 0
    try:
        for thread_id in _process_thread_ids():
            os.sched_setaffinity(thread_id, set(cpus))
            applied += 1
    except OSError as exc:
        return applied, f"{type(exc).__name__}: {exc}"[:256]
    return applied, None


def _restore_process_thread_affinity(cpus: tuple[int, ...] | None) -> bool | None:
    if cpus is None:
        return None
    if not hasattr(os, "sched_setaffinity"):
        return False
    restored = True
    for thread_id in _process_thread_ids():
        try:
            os.sched_setaffinity(thread_id, set(cpus))
        except OSError:
            restored = False
    return restored


def _batch_indices(count: int, batch_size: int, *, shuffle: bool) -> list[list[int]]:
    indices = list(range(count))
    if shuffle:
        random.shuffle(indices)
    return [indices[start:start + batch_size] for start in range(0, count, batch_size)]


def masked_token_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
) -> torch.Tensor:
    if logits.ndim != 3 or targets.shape != logits.shape[:2] or loss_mask.shape != targets.shape:
        raise ValueError("logits, targets and loss_mask shapes do not align")
    count = int(loss_mask.sum().item())
    if count < 1:
        raise ValueError("batch has no supervised completion tokens")
    per_token = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).view_as(targets)
    return (per_token * loss_mask.to(per_token.dtype)).sum() / count


def _resource_guard(*, base_cpu_threads: int = 2) -> dict[str, Any]:
    snapshot = read_resource_pressure()
    temperatures = snapshot.get("temperature_by_domain_c", {})
    battery = temperatures.get("battery")
    cpu = temperatures.get("cpu")
    pressure = snapshot.get("pressure_level")
    free = snapshot.get("storage_free_bytes")
    if pressure == "critical":
        raise TrainingSafetyStop("resource pressure became critical")
    if isinstance(free, int) and free < 4 * 1024**3:
        raise TrainingSafetyStop(f"storage free space fell below 4 GiB: {free}")

    # Battery temperature is a progressive workload signal, not a stop gate.
    # Preserve the training batch/optimizer contract while reducing CPU
    # parallelism and inserting short cooling intervals as heat accumulates.
    thermal_scale = 1.0
    thermal_policy_flags: list[str] = []
    device = temperatures.get("device")
    if device is not None:
        if device >= 55.0:
            device_scale = 0.1
        elif device >= 52.0:
            device_scale = 0.2
        elif device >= 48.0:
            device_scale = 0.4
        elif device >= 45.0:
            device_scale = 0.7
        elif device >= 42.0:
            device_scale = 0.9
        else:
            device_scale = 1.0
        thermal_scale = min(thermal_scale, device_scale)
    if battery is not None:
        if battery >= 42.0:
            battery_scale = 0.25
        elif battery >= 41.0:
            battery_scale = 0.4
        elif battery >= 40.0:
            battery_scale = 0.55
        elif battery >= 39.0:
            battery_scale = 0.7
        elif battery >= 38.0:
            battery_scale = 0.85
        else:
            battery_scale = 1.0
        thermal_scale = min(thermal_scale, battery_scale)
    if cpu is not None:
        if cpu >= 90.0:
            cpu_scale = 0.25
        elif cpu >= 85.0:
            cpu_scale = 0.4
        elif cpu >= 80.0:
            cpu_scale = 0.55
        elif cpu >= 75.0:
            cpu_scale = 0.7
        elif cpu >= 70.0:
            cpu_scale = 0.85
        else:
            cpu_scale = 1.0
        thermal_scale = min(thermal_scale, cpu_scale)
    android_thermal = snapshot.get("android_thermal")
    android_thermal_error = snapshot.get("android_thermal_error")
    if not isinstance(android_thermal, dict):
        # Missing Android thermal telemetry is not evidence of a cool device.
        # Keep training available, but cap admission until the sidecar recovers.
        thermal_scale = min(thermal_scale, 0.75)
        thermal_policy_flags.append("telemetry_degraded")
    if isinstance(android_thermal, dict):
        status = android_thermal.get("thermal_status")
        if isinstance(status, int) and not isinstance(status, bool):
            if status >= 6:
                thermal_scale = min(thermal_scale, 0.1)
            elif status >= 4:
                thermal_scale = min(thermal_scale, 0.2)
            elif status >= 3:
                thermal_scale = min(thermal_scale, 0.35)
            elif status == 2:
                thermal_scale = min(thermal_scale, 0.55)
            elif status == 1:
                thermal_scale = min(thermal_scale, 0.8)
        headroom = android_thermal.get("thermal_headroom_30s")
        if isinstance(headroom, (int, float)) and not isinstance(headroom, bool) and math.isfinite(float(headroom)):
            if headroom >= 1.0:
                thermal_scale = min(thermal_scale, 0.25)
            elif headroom >= 0.95:
                thermal_scale = min(thermal_scale, 0.5)
            elif headroom >= 0.85:
                thermal_scale = min(thermal_scale, 0.75)
            elif headroom >= 0.7:
                thermal_scale = min(thermal_scale, 0.9)
    recommended_threads = max(1, min(base_cpu_threads, math.floor(base_cpu_threads * thermal_scale)))
    cooldown_delay = 0.0
    if battery is not None and battery >= 38.0:
        cooldown_delay = min(1.0, 0.15 * (battery - 37.0))
    if cpu is not None and cpu >= 75.0:
        cooldown_delay = max(cooldown_delay, min(0.75, 0.05 * (cpu - 70.0)))
    if isinstance(android_thermal, dict):
        status = android_thermal.get("thermal_status")
        if isinstance(status, int) and not isinstance(status, bool) and status >= 2:
            cooldown_delay = max(cooldown_delay, min(1.0, 0.25 * (status - 1)))
    elif android_thermal_error or android_thermal is None:
        cooldown_delay = max(cooldown_delay, 0.25)
    return {
        "pressure_level": pressure,
        "ram_available_bytes": snapshot.get("ram_available_bytes"),
        "storage_free_bytes": free,
        "temperature_by_domain_c": temperatures,
        "battery_temperature_c": battery,
        "cpu_temperature_c": cpu,
        "android_thermal": android_thermal,
        "device_sensor_temperature_c": device,
        "device_sensor_semantics": "generic_device_thermal_zone_not_verified_as_exterior_temperature",
        "exterior_temperature_c": None,
        "exterior_temperature_verified": False,
        "android_thermal_error": android_thermal_error,
        "thermal_policy_flags": thermal_policy_flags,
        "recommended_cpu_threads": recommended_threads,
        "thermal_throttle_scale": round(thermal_scale, 4),
        "cooldown_delay_s": round(cooldown_delay, 3),
        "thermal_policy": "progressive_battery_device_cpu_and_android_thermal_throttle_no_battery_40c_stop",
    }


def _apply_training_load_policy(
    policy: dict[str, Any],
    base_cpu_threads: int,
    *,
    base_core_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    applied: dict[str, Any] = {}
    if base_core_policy is not None:
        throttle = policy.get("thermal_throttle_scale", 1.0)
        if isinstance(throttle, bool) or not isinstance(throttle, (int, float)) or not math.isfinite(float(throttle)):
            throttle = 1.0
        throttle = min(1.0, max(0.1, float(throttle)))
        dynamic_core_policy = plan_cpu_core_policy(
            allowed_cpus=base_core_policy["allowed_cpus"],
            allocation_ratio=float(base_core_policy["allocation_ratio"]) * throttle,
            distribution_ratio=float(base_core_policy["distribution_ratio"]),
            max_worker_slots=base_cpu_threads,
        )
        affinity_applied_threads, affinity_error = _set_process_thread_affinity(
            tuple(dynamic_core_policy["distribution_cpus"]),
        )
        effective_threads = min(base_cpu_threads, int(dynamic_core_policy["active_slots"]))
        torch.set_num_threads(max(1, effective_threads))
        applied = {
            "active_slots": effective_threads,
            "effective_allocation_ratio": dynamic_core_policy["allocation_ratio"],
            "distribution_ratio": dynamic_core_policy["distribution_ratio"],
            "distribution_cpus": list(dynamic_core_policy["distribution_cpus"]),
            "affinity_applied_threads": affinity_applied_threads,
            "affinity_error": affinity_error,
        }
    else:
        recommended = policy.get("recommended_cpu_threads", base_cpu_threads)
        if isinstance(recommended, int) and not isinstance(recommended, bool):
            effective_threads = max(1, min(base_cpu_threads, recommended))
            torch.set_num_threads(effective_threads)
            applied["active_slots"] = effective_threads
    delay = policy.get("cooldown_delay_s", 0.0)
    if (
        isinstance(delay, (int, float))
        and not isinstance(delay, bool)
        and math.isfinite(float(delay))
        and delay > 0
    ):
        time.sleep(min(1.0, max(0.0, float(delay))))
    applied["cooldown_delay_s"] = min(1.0, max(0.0, float(delay))) if isinstance(delay, (int, float)) and not isinstance(delay, bool) and math.isfinite(float(delay)) else 0.0
    return applied


def evaluate(
    model: HNetLite,
    examples: list[dict[str, list[int]]],
    *,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_supervised = 0
    boundary_count = 0
    valid_count = 0
    chunk_count = 0
    with torch.no_grad():
        for batch_ids in _batch_indices(len(examples), batch_size, shuffle=False):
            inputs, targets, loss_mask, lengths = collate_examples([examples[i] for i in batch_ids])
            attention_mask = torch.arange(inputs.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
            output = model(inputs, attention_mask=attention_mask)
            count = int(loss_mask.sum().item())
            loss = masked_token_loss(output.logits, targets, loss_mask)
            total_loss += float(loss.item()) * count
            total_supervised += count
            boundary_count += int(output.boundary_mask.sum().item())
            valid_count += int(attention_mask.sum().item())
            chunk_count += int(output.chunk_lengths.sum().item())
    return {
        "loss": total_loss / max(1, total_supervised),
        "supervised_tokens": total_supervised,
        "boundary_rate": boundary_count / max(1, valid_count),
        "chunk_rate": chunk_count / max(1, valid_count),
        "compression_ratio": valid_count / max(1, chunk_count),
    }


def atomic_torch_save(value: dict[str, Any], destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        torch.save(value, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _checkpoint_payload(
    model: HNetLite,
    tokenizer: ByteTokenizer,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    train_hash: str,
    valid_hash: str,
    train_metrics: dict[str, Any],
    validation_metrics: dict[str, Any] | None,
    epoch_metrics: list[dict[str, Any]],
    training_signature: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "architecture": "HNetLite",
        "architecture_note": "H-Net-inspired DC-M CPU adaptation; GRU dechunker replaces upstream Mamba2 scan",
        "model_config": {
            "vocab_size": tokenizer.vocab_size,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
            "boundary_threshold": model.router.threshold,
            "boundary_target_density": model.boundary_target_density,
            "boundary_aux_coefficient": model.boundary_aux_coefficient,
        },
        "tokenizer_kind": "byte",
        "tokenizer_vocab": tokenizer.id_to_char,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "validation_pending": validation_metrics is None,
        "epoch_metrics": epoch_metrics,
        "training_signature": training_signature,
        "train_data_sha256": train_hash,
        "valid_data_sha256": valid_hash,
        "python_random_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }


def train(config_path: Path, *, epochs_override: int | None = None,
          train_limit: int | None = None, valid_limit: int | None = None,
          output_dir_override: Path | None = None,
          resume_checkpoint_path: Path | None = None,
          initialize_from_checkpoint_path: Path | None = None) -> dict[str, Any]:
    if resume_checkpoint_path is not None and initialize_from_checkpoint_path is not None:
        raise ValueError("resume and initialize-from are mutually exclusive")
    config = load_config(config_path)
    epochs = epochs_override if epochs_override is not None else int(config.get("epochs", 2))
    if isinstance(epochs, bool) or not 1 <= epochs <= 100:
        raise ValueError("epochs must be in [1, 100]")
    batch_size = int(config.get("batch_size", 4))
    max_sequence_tokens = int(config.get("max_sequence_tokens", 1536))
    cpu_threads = int(config.get("cpu_threads", 2))
    if not 1 <= batch_size <= 16 or not 128 <= max_sequence_tokens <= 8192 or not 1 <= cpu_threads <= 8:
        raise ValueError("batch_size/max_sequence_tokens/cpu_threads are outside safe limits")
    try:
        original_affinity = tuple(sorted(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        original_affinity = None
    core_policy = plan_cpu_core_policy(
        allowed_cpus=original_affinity,
        allocation_ratio=float(config.get("cpu_core_allocation_ratio", 1.0)),
        distribution_ratio=float(config.get("cpu_core_distribution_ratio", 1.0)),
        max_worker_slots=cpu_threads,
    )
    configured_cpu_threads = cpu_threads
    cpu_threads = min(cpu_threads, int(core_policy["active_slots"]))
    affinity_applied_threads, affinity_error = _set_process_thread_affinity(
        tuple(core_policy["distribution_cpus"]),
    )
    torch.set_num_threads(cpu_threads)
    seed = int(config.get("seed", 20261115))
    random.seed(seed)
    torch.manual_seed(seed)

    tokenizer = ByteTokenizer()
    train_path = resolve_path(str(config["train_data"]))
    valid_path = resolve_path(str(config["valid_data"]))
    raw_train = read_jsonl(train_path)
    raw_valid = read_jsonl(valid_path)
    if train_limit is not None:
        raw_train = raw_train[:max(1, train_limit)]
    if valid_limit is not None:
        raw_valid = raw_valid[:max(1, valid_limit)]
    train_examples, train_data_report = prepare_rows(
        raw_train, tokenizer, max_sequence_tokens=max_sequence_tokens
    )
    valid_examples, valid_data_report = prepare_rows(
        raw_valid, tokenizer, max_sequence_tokens=max_sequence_tokens
    )

    model_cfg = config.get("model", {})
    optimizer_cfg = config.get("optimizer", {})
    if not isinstance(model_cfg, dict) or not isinstance(optimizer_cfg, dict):
        raise TypeError("model and optimizer config sections must be objects")
    model = HNetLite(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=int(model_cfg.get("embedding_dim", 32)),
        hidden_dim=int(model_cfg.get("hidden_dim", 32)),
        boundary_threshold=float(model_cfg.get("boundary_threshold", 0.5)),
        boundary_target_density=float(model_cfg.get("boundary_target_density", 0.18)),
        boundary_aux_coefficient=float(model_cfg.get("boundary_aux_coefficient", config.get("boundary_auxiliary_weight", 0.05))),
    ).cpu()
    learning_rate = float(optimizer_cfg.get("learning_rate", 0.0005))
    weight_decay = float(optimizer_cfg.get("weight_decay", 0.01))
    if not math.isfinite(weight_decay) or not 0.0 <= weight_decay <= 1.0:
        raise ValueError("optimizer weight_decay must be within [0, 1]")
    if not math.isfinite(learning_rate) or not 1e-5 <= learning_rate <= 0.01:
        raise ValueError("optimizer learning_rate must be within [1e-5, 1e-2]")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    training_signature = {
        "batch_size": batch_size,
        "max_sequence_tokens": max_sequence_tokens,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "train_examples": len(train_examples),
        "valid_examples": len(valid_examples),
        "seed": seed,
    }

    if resume_checkpoint_path is not None:
        resume_checkpoint_path = Path(resume_checkpoint_path).expanduser().resolve(strict=True)
        output_dir = output_dir_override or resume_checkpoint_path.parent
        if output_dir.resolve() != resume_checkpoint_path.parent:
            raise ValueError("resume checkpoint must be inside the selected output directory")
    else:
        output_dir = output_dir_override or resolve_path(
            str(config.get("output_dir", "learning/experiments/hnet_lite_code_warmup"))
        )
    if initialize_from_checkpoint_path is not None:
        initialize_from_checkpoint_path = Path(initialize_from_checkpoint_path).expanduser().resolve(strict=True)
    output_dir.mkdir(parents=True, exist_ok=resume_checkpoint_path is not None)
    checkpoint_path = output_dir / "candidate.pt"
    if resume_checkpoint_path is not None and resume_checkpoint_path != checkpoint_path:
        raise ValueError("resume checkpoint must be candidate.pt inside its experiment directory")
    history_path = output_dir / "history.jsonl"
    report_path = output_dir / "report.json"
    train_hash = sha256_file(train_path)
    valid_hash = sha256_file(valid_path)
    start_epoch = 1
    epoch_metrics: list[dict[str, Any]] = []
    pending_validation: dict[str, Any] | None = None
    if resume_checkpoint_path is not None:
        saved = torch.load(resume_checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(saved, dict) or saved.get("schema_version") != 2 or saved.get("architecture") != "HNetLite":
            raise ValueError("resume checkpoint schema or architecture is not supported")
        if saved.get("train_data_sha256") != train_hash or saved.get("valid_data_sha256") != valid_hash:
            raise ValueError("resume checkpoint dataset fingerprints do not match")
        expected_model_config = {
            "vocab_size": tokenizer.vocab_size,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
            "boundary_threshold": model.router.threshold,
            "boundary_target_density": model.boundary_target_density,
            "boundary_aux_coefficient": model.boundary_aux_coefficient,
        }
        if saved.get("model_config") != expected_model_config:
            raise ValueError("resume checkpoint model configuration does not match")
        if saved.get("training_signature") != training_signature:
            raise ValueError("resume checkpoint training parameters or selected dataset size do not match")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        start_epoch = int(saved["epoch"]) + 1
        epoch_metrics = list(saved.get("epoch_metrics", []))
        if saved.get("python_random_state") is not None:
            random.setstate(saved["python_random_state"])
        if saved.get("torch_rng_state") is not None:
            torch.set_rng_state(saved["torch_rng_state"])
        if saved.get("validation_pending"):
            pending_validation = saved.get("train_metrics")
    elif initialize_from_checkpoint_path is not None:
        initial = torch.load(
            initialize_from_checkpoint_path, map_location="cpu", weights_only=False,
        )
        if not isinstance(initial, dict) or initial.get("schema_version") != 2 or initial.get("architecture") != "HNetLite":
            raise ValueError("initialization checkpoint schema or architecture is not supported")
        expected_model_config = {
            "vocab_size": tokenizer.vocab_size,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
            "boundary_threshold": model.router.threshold,
            "boundary_target_density": model.boundary_target_density,
            "boundary_aux_coefficient": model.boundary_aux_coefficient,
        }
        if initial.get("model_config") != expected_model_config:
            raise ValueError("initialization checkpoint model configuration does not match")
        model.load_state_dict(initial["model_state_dict"], strict=True)

    started = time.time()
    report: dict[str, Any] = {
        "schema_version": 2,
        "experiment": config.get("experiment_name", "dc-m01-hnet-lite"),
        "status": "running",
        "architecture": "HNetLite",
        "architecture_note": "H-Net-inspired DC-M CPU adaptation; GRU dechunker replaces upstream Mamba2 scan",
        "source_repository": "https://github.com/goombalab/hnet",
        "config_path": str(config_path),
        "config": config,
        "train_data": str(train_path),
        "valid_data": str(valid_path),
        "train_data_sha256": train_hash,
        "valid_data_sha256": valid_hash,
        "train_data_report": train_data_report,
        "valid_data_report": valid_data_report,
        "train_limit": train_limit,
        "valid_limit": valid_limit,
        "model_config": model_cfg,
        "epochs_requested": epochs,
        "epochs_completed": start_epoch - 1,
        "cpu_core_policy": {
            **core_policy,
            "configured_cpu_threads": configured_cpu_threads,
            "effective_cpu_threads": cpu_threads,
            "affinity_applied_threads": affinity_applied_threads,
            "affinity_applied": affinity_applied_threads > 0 and affinity_error is None,
            "affinity_error": affinity_error,
        },
        "resumed_from_checkpoint": str(resume_checkpoint_path) if resume_checkpoint_path else None,
        "initialized_from_checkpoint": str(initialize_from_checkpoint_path) if initialize_from_checkpoint_path else None,
        "auto_promote": False,
        "active_checkpoint_modified": False,
        "started_at_unix": started,
        "epoch_metrics": epoch_metrics,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")

    try:
        if pending_validation is not None:
            report["cpu_core_policy"]["last_thermal_adjustment"] = _apply_training_load_policy(
                _resource_guard(base_cpu_threads=cpu_threads), cpu_threads,
                base_core_policy=core_policy,
            )
            pending_epoch = int(pending_validation["epoch"])
            validation = evaluate(model, valid_examples, batch_size=batch_size)
            metric = {
                **pending_validation,
                "validation": validation,
                "resource_snapshot": _resource_guard(),
                "validation_recovered_after_resume": True,
                "completed_at_unix": time.time(),
            }
            epoch_metrics.append(metric)
            atomic_torch_save(
                _checkpoint_payload(
                    model, tokenizer, optimizer, epoch=pending_epoch,
                    train_hash=train_hash, valid_hash=valid_hash,
                    train_metrics=pending_validation,
                    validation_metrics=validation, epoch_metrics=epoch_metrics,
                    training_signature=training_signature,
                ),
                checkpoint_path,
            )
            report["epoch_metrics"] = epoch_metrics
            report["epochs_completed"] = max(int(report["epochs_completed"]), pending_epoch)
            report["checkpoint_phase"] = "epoch_validation_complete"
            report["checkpoint_sha256"] = sha256_file(checkpoint_path)
            with history_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(metric, ensure_ascii=False, sort_keys=True) + chr(10))
                stream.flush()
                os.fsync(stream.fileno())
            print(
                f"epoch_validation_recovered={pending_epoch} valid_loss={validation['loss']:.5f}",
                flush=True,
            )

        for epoch in range(start_epoch, epochs + 1):
            model.train()
            running_loss = 0.0
            running_supervised = 0
            boundary_count = 0
            valid_token_count = 0
            chunk_count = 0
            batches = _batch_indices(len(train_examples), batch_size, shuffle=True)
            for batch_number, batch_ids in enumerate(batches, 1):
                if batch_number == 1 or batch_number % 5 == 0:
                    report["cpu_core_policy"]["last_thermal_adjustment"] = _apply_training_load_policy(
                        _resource_guard(base_cpu_threads=cpu_threads), cpu_threads,
                        base_core_policy=core_policy,
                    )
                inputs, targets, loss_mask, lengths = collate_examples(
                    [train_examples[index] for index in batch_ids]
                )
                attention_mask = torch.arange(inputs.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
                optimizer.zero_grad(set_to_none=True)
                output = model(inputs, attention_mask=attention_mask)
                next_token_loss = masked_token_loss(output.logits, targets, loss_mask)
                loss = next_token_loss + output.auxiliary_loss
                if not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError(f"non-finite training loss at epoch {epoch}, batch {batch_number}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                supervised = int(loss_mask.sum().item())
                running_loss += float(next_token_loss.item()) * supervised
                running_supervised += supervised
                boundary_count += int(output.boundary_mask.sum().item())
                valid_token_count += int(attention_mask.sum().item())
                chunk_count += int(output.chunk_lengths.sum().item())
                interval = int(config.get("log_interval", 10))
                if batch_number % interval == 0 or batch_number == len(batches):
                    print(
                        f"epoch={epoch}/{epochs} batch={batch_number}/{len(batches)} "
                        f"loss={running_loss / max(1, running_supervised):.5f} "
                        f"boundary_rate={boundary_count / max(1, valid_token_count):.3f}",
                        flush=True,
                    )

            train_metrics = {
                "epoch": epoch,
                "train_loss": running_loss / max(1, running_supervised),
                "train_supervised_tokens": running_supervised,
                "train_boundary_rate": boundary_count / max(1, valid_token_count),
                "train_chunk_rate": chunk_count / max(1, valid_token_count),
                "train_compression_ratio": valid_token_count / max(1, chunk_count),
            }
            report["epochs_completed"] = epoch
            report["checkpoint_phase"] = "epoch_training_complete_validation_pending"
            atomic_torch_save(
                _checkpoint_payload(
                    model, tokenizer, optimizer, epoch=epoch,
                    train_hash=train_hash, valid_hash=valid_hash,
                    train_metrics=train_metrics, validation_metrics=None,
                    epoch_metrics=epoch_metrics, training_signature=training_signature,
                ),
                checkpoint_path,
            )
            report["checkpoint_sha256"] = sha256_file(checkpoint_path)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")

            report["cpu_core_policy"]["last_thermal_adjustment"] = _apply_training_load_policy(
                _resource_guard(base_cpu_threads=cpu_threads), cpu_threads,
                base_core_policy=core_policy,
            )
            validation = evaluate(model, valid_examples, batch_size=batch_size)
            metric = {
                **train_metrics,
                "validation": validation,
                "resource_snapshot": _resource_guard(),
                "completed_at_unix": time.time(),
            }
            epoch_metrics.append(metric)
            atomic_torch_save(
                _checkpoint_payload(
                    model, tokenizer, optimizer, epoch=epoch,
                    train_hash=train_hash, valid_hash=valid_hash,
                    train_metrics=train_metrics, validation_metrics=validation,
                    epoch_metrics=epoch_metrics, training_signature=training_signature,
                ),
                checkpoint_path,
            )
            with history_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(metric, ensure_ascii=False, sort_keys=True) + chr(10))
                stream.flush()
                os.fsync(stream.fileno())
            report["epoch_metrics"] = epoch_metrics
            report["checkpoint_phase"] = "epoch_validation_complete"
            print(
                f"epoch_complete={epoch} train_loss={metric['train_loss']:.5f} "
                f"valid_loss={validation['loss']:.5f} "
                f"valid_boundary_rate={validation['boundary_rate']:.3f} "
                f"compression_ratio={validation['compression_ratio']:.2f}",
                flush=True,
            )
        report["status"] = "completed"
    except TrainingSafetyStop as exc:
        report["status"] = "safety_stopped"
        report["stop_reason"] = str(exc)
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["cpu_affinity_restored"] = _restore_process_thread_affinity(original_affinity)
        report["finished_at_unix"] = time.time()
        report["elapsed_seconds"] = report["finished_at_unix"] - started
        report["checkpoint_path"] = str(checkpoint_path) if checkpoint_path.exists() else None
        report["checkpoint_sha256"] = sha256_file(checkpoint_path) if checkpoint_path.exists() else None
        report["active_checkpoint_modified"] = False
        report["auto_promote"] = False
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/hnet_lite_code_warmup.json")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--valid-limit", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", default=None, help="resume the same HNetLite stage from candidate.pt")
    parser.add_argument("--initialize-from", default=None, help="warm-start a new stage from an HNetLite candidate.pt")
    args = parser.parse_args()
    if args.train_limit is not None and args.train_limit < 1:
        parser.error("--train-limit must be positive")
    if args.valid_limit is not None and args.valid_limit < 1:
        parser.error("--valid-limit must be positive")
    if args.output_dir:
        output_dir = resolve_path(args.output_dir)
    else:
        output_dir = None
    result = train(
        resolve_path(args.config),
        epochs_override=args.epochs,
        train_limit=args.train_limit,
        valid_limit=args.valid_limit,
        output_dir_override=output_dir,
        resume_checkpoint_path=resolve_path(args.resume) if args.resume else None,
        initialize_from_checkpoint_path=resolve_path(args.initialize_from) if args.initialize_from else None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
