"""Isolated SFT jobs with explicit evaluation, promotion and guarded rollback."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]

from src.foundations.runtime.feature_freeze import FeatureFreezeController


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


class LearningJobManager:
    SCHEMA_VERSION = 1

    def __init__(self, root: str | Path = PROJECT_ROOT) -> None:
        self.root = Path(root).resolve()
        self.jobs_dir = self.root / "learning" / "jobs"
        self.active_checkpoint = self.root / "checkpoints" / "dc_m01_tiny.pt"
        freeze_path = os.environ.get("DCM01_FEATURE_FREEZE_PATH") or (self.root / "configs" / "feature_freeze.json")
        self.freeze_policy = FeatureFreezeController(freeze_path)

    @contextmanager
    def _active_guard(self):
        lock_path = self.root / "runtime" / "active_checkpoint.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _job_dir(self, job_id: str) -> Path:
        if not isinstance(job_id, str) or not job_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in job_id):
            raise ValueError("invalid learning job id")
        path = (self.jobs_dir / job_id).resolve()
        if not path.is_relative_to(self.jobs_dir.resolve()):
            raise ValueError("job path escaped learning jobs directory")
        return path

    def _lock(self, job_id: str):
        path = self._job_dir(job_id)
        path.mkdir(parents=True, exist_ok=True)
        return (path / ".job.lock").open("a", encoding="utf-8")

    def _read(self, job_id: str) -> dict[str, Any]:
        path = self._job_dir(job_id) / "job.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError(f"invalid learning job record: {job_id}")
        return value

    def _write(self, job_id: str, value: dict[str, Any]) -> None:
        directory = self._job_dir(job_id)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".job.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, directory / "job.json")
        finally:
            temporary.unlink(missing_ok=True)

    def create_job(
        self,
        *,
        config_path: str | Path,
        epochs: int,
        include_approved_teachers: bool = True,
        auto_promote: bool = False,
    ) -> dict[str, Any]:
        if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be an integer between 1 and 10000")
        if not isinstance(include_approved_teachers, bool) or not isinstance(auto_promote, bool):
            raise TypeError("job flags must be booleans")
        config = Path(config_path).expanduser()
        if not config.is_absolute():
            config = self.root / config
        if not config.is_file():
            raise FileNotFoundError(f"training config not found: {config}")
        job_id = f"train-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        job_dir = self._job_dir(job_id)
        checkpoint_dir = job_dir / "checkpoints"
        logs_dir = job_dir / "logs"
        checkpoint_dir.mkdir(parents=True)
        logs_dir.mkdir(parents=True)
        frozen_config = job_dir / "experiment.json"
        shutil.copyfile(config, frozen_config)
        initial_checkpoint_sha256 = None
        initial_model_config = None
        initial_checkpoint_snapshot = None
        with self._active_guard():
            if self.active_checkpoint.is_file():
                import torch
                initial_dir = job_dir / "initial"
                initial_dir.mkdir(parents=True, exist_ok=True)
                initial_checkpoint_snapshot = initial_dir / "active_checkpoint.pt"
                _atomic_copy(self.active_checkpoint, initial_checkpoint_snapshot)
                active = torch.load(initial_checkpoint_snapshot, map_location="cpu", weights_only=False)
                initial_model_config = active.get("model_config") if isinstance(active, dict) else None
                if not isinstance(initial_model_config, dict) or active.get("model_type") != "tiny_char_gru":
                    raise ValueError("active checkpoint is not a valid TinyCharGRU checkpoint")
                frozen_data = json.loads(frozen_config.read_text(encoding="utf-8"))
                transfer_options = frozen_data.get("checkpoint_transfer", {})
                if not isinstance(transfer_options, dict):
                    raise ValueError("checkpoint_transfer must be a JSON object")
                allow_width_expansion = transfer_options.get("allow_width_expansion", False)
                allow_attention_disable = transfer_options.get("allow_attention_disable", False)
                if not isinstance(allow_width_expansion, bool) or not isinstance(allow_attention_disable, bool):
                    raise ValueError("checkpoint_transfer opt-in flags must be booleans")
                active_embedding = int(initial_model_config["embedding_dim"])
                active_hidden = int(initial_model_config["hidden_dim"])
                requested_embedding = int(frozen_data.get("embedding_dim", active_embedding))
                requested_hidden = int(frozen_data.get("hidden_dim", active_hidden))
                if allow_width_expansion:
                    if requested_embedding < active_embedding or requested_hidden < active_hidden:
                        raise ValueError("checkpoint_transfer cannot shrink active model dimensions")
                    frozen_data["embedding_dim"] = requested_embedding
                    frozen_data["hidden_dim"] = requested_hidden
                else:
                    frozen_data["embedding_dim"] = active_embedding
                    frozen_data["hidden_dim"] = active_hidden
                active_attention = bool(initial_model_config.get("attention_io_mode", False))
                requested_attention = bool(frozen_data.get("attention_io_mode", active_attention))
                if allow_attention_disable:
                    if requested_attention and not active_attention:
                        raise ValueError("checkpoint_transfer cannot enable attention during warm transfer")
                    if not active_attention and not requested_attention:
                        frozen_data["attention_io_mode"] = active_attention
                    else:
                        frozen_data["attention_io_mode"] = requested_attention
                else:
                    frozen_data["attention_io_mode"] = active_attention
                frozen_config.write_text(
                    json.dumps(frozen_data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                initial_checkpoint_sha256 = _sha256(initial_checkpoint_snapshot)
        row = {
            "schema_version": self.SCHEMA_VERSION,
            "id": job_id,
            "state": "queued",
            "pid": None,
            "created_at_unix": time.time(),
            "started_at_unix": None,
            "finished_at_unix": None,
            "config_path": str(frozen_config),
            "source_config_path": str(config),
            "config_sha256": _sha256(frozen_config),
            "epochs": epochs,
            "include_approved_teachers": include_approved_teachers,
            "auto_promote": auto_promote,
            "job_dir": str(job_dir),
            "checkpoint_dir": str(checkpoint_dir),
            "logs_dir": str(logs_dir),
            "candidate_checkpoint": str(checkpoint_dir / "dc_m01_tiny.pt"),
            "initial_checkpoint": str(initial_checkpoint_snapshot) if initial_checkpoint_sha256 else None,
            "initial_checkpoint_sha256": initial_checkpoint_sha256,
            "initial_model_config": initial_model_config,
            "evaluation": None,
            "promoted_sha256": None,
            "rollback_checkpoint": None,
            "error": None,
        }
        self._write(job_id, row)
        return row

    @staticmethod
    def _pid_is_alive(pid: int) -> bool:
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1:
            return False
        stat_path = Path(f"/proc/{pid}/stat")
        try:
            stat = stat_path.read_text(encoding="utf-8")
            fields = stat.rsplit(")", 1)[1].split()
            if fields and fields[0] in {"Z", "X"}:
                return False
        except OSError:
            pass
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    @staticmethod
    def _latest_progress(row: dict[str, Any]) -> dict[str, Any] | None:
        history_path = Path(row.get("logs_dir", "")) / "train_history.jsonl"
        if not history_path.is_file():
            return None
        try:
            with history_path.open("rb") as stream:
                size = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, size - 64 * 1024))
                tail = stream.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        latest = None
        for line in reversed(tail.splitlines()):
            if not line.strip():
                continue
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and isinstance(candidate.get("epoch"), int):
                latest = candidate
                break
        if latest is None:
            return None
        generation = latest.get("valid_generation_evaluation")
        if not isinstance(generation, dict):
            generation = {}
        epoch = int(latest["epoch"])
        total_epochs = row.get("epochs")
        return {
            "epoch": epoch,
            "epochs": total_epochs,
            "progress_percent": (
                round(min(100.0, epoch / total_epochs * 100.0), 2)
                if isinstance(total_epochs, int) and total_epochs > 0 else None
            ),
            "train_loss": latest.get("train_loss"),
            "valid_loss": latest.get("valid_loss"),
            "valid_exact_matches": latest.get("valid_exact_matches"),
            "valid_examples": latest.get("valid_examples"),
            "generation_scope": generation.get("scope"),
            "full_exact_check_performed": bool(generation.get("full_exact_check_performed")),
            "full_exact_matches": generation.get("full_exact_matches"),
            "full_examples": generation.get("examples_total"),
        }

    @classmethod
    def _with_progress(cls, row: dict[str, Any]) -> dict[str, Any]:
        result = dict(row)
        result["progress"] = cls._latest_progress(row)
        return result

    def refresh_job(self, job_id: str) -> dict[str, Any]:
        lock = self._lock(job_id)
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            row = self._read(job_id)
            state = row.get("state")
            if state not in {"starting", "running", "cancelling"}:
                return self._with_progress(row)
            pid = row.get("pid")
            alive = self._pid_is_alive(pid) if isinstance(pid, int) and not isinstance(pid, bool) else False
            started_at = row.get("started_at_unix")
            stale_without_pid = (
                pid is None
                and isinstance(started_at, (int, float))
                and time.time() - float(started_at) > 60.0
            )
            if not alive and (pid is not None or stale_without_pid):
                cancelled = state == "cancelling"
                row.update({
                    "state": "cancelled" if cancelled else "failed",
                    "error": None if cancelled else "worker_process_exited_without_final_status",
                    "finished_at_unix": time.time(),
                    "updated_at_unix": time.time(),
                })
                self._write(job_id, row)
            elif alive and state == "starting":
                row["state"] = "running"
                row["updated_at_unix"] = time.time()
                self._write(job_id, row)
            return self._with_progress(row)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def get(self, job_id: str) -> dict[str, Any]:
        return self.refresh_job(job_id)

    def list(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        if not self.jobs_dir.is_dir():
            return []
        rows = []
        for directory in sorted(self.jobs_dir.iterdir(), key=lambda item: item.name, reverse=True):
            if directory.is_dir() and (directory / "job.json").is_file():
                try:
                    rows.append(self.refresh_job(directory.name))
                except (OSError, ValueError, json.JSONDecodeError):
                    continue
                if len(rows) >= limit:
                    break
        return rows

    def update_job(self, job_id: str, **updates: Any) -> dict[str, Any]:
        allowed = {
            "state", "pid", "started_at_unix", "finished_at_unix", "evaluation",
            "promoted_sha256", "rollback_checkpoint", "error", "process_returncode",
        }
        unknown = set(updates) - allowed
        if unknown:
            raise ValueError(f"unsupported job fields: {', '.join(sorted(unknown))}")
        lock = self._lock(job_id)
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            row = self._read(job_id)
            row.update(updates)
            row["updated_at_unix"] = time.time()
            self._write(job_id, row)
            return row
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def start_job(self, job_id: str) -> dict[str, Any]:
        self.freeze_policy.require_enabled("model.student_training")
        self.freeze_policy.require_enabled("model.weight_mutation")
        row = self.get(job_id)
        if row.get("auto_promote"):
            self.freeze_policy.require_enabled("model.student_promotion")
            self._require_runtime_stopped()
        if row["state"] != "queued":
            raise RuntimeError(f"job cannot start from state: {row['state']}")
        self.update_job(job_id, state="starting", started_at_unix=time.time(), error=None)
        log_path = Path(row["logs_dir"]) / "worker.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("ab") as log:
                child = subprocess.Popen(
                    [sys.executable, "-m", "src.ai.native.learning_jobs", "_worker", job_id],
                    cwd=self.root,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except Exception as exc:
            self.update_job(
                job_id, state="failed", error=f"worker_start_failed: {type(exc).__name__}: {str(exc)[:1000]}",
                finished_at_unix=time.time(),
            )
            raise
        lock = self._lock(job_id)
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            current = self._read(job_id)
            current["pid"] = child.pid
            cancel_requested = current["state"] == "cancelling"
            if current["state"] == "starting":
                current["state"] = "running"
            current["updated_at_unix"] = time.time()
            self._write(job_id, current)
            if cancel_requested:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
        return self.refresh_job(job_id)

    def _candidate_report_from_history(
        self,
        checkpoint_path: Path,
        config_path: Path,
        logs_dir: Path,
    ) -> dict[str, Any] | None:
        """Reuse a candidate's saved full validation only when dataset/checkpoint lineage matches."""
        import torch

        from src.ai.native.model import ByteTokenizer
        from src.ai.native.train_sft import _dataset_fingerprint, read_jsonl

        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            valid_path = Path(config.get("valid_data", "data/valid.jsonl"))
            train_path = Path(config.get("train_data", "data/train.jsonl"))
            if not valid_path.is_absolute():
                valid_path = self.root / valid_path
            if not train_path.is_absolute():
                train_path = self.root / train_path
            if not valid_path.is_file() or not train_path.is_file():
                return None
            train_rows = read_jsonl(train_path)
            valid_rows = read_jsonl(valid_path)
            fingerprint = _dataset_fingerprint(train_rows, valid_rows)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if not isinstance(checkpoint, dict) or checkpoint.get("dataset_fingerprint") != fingerprint:
                return None
            epoch = checkpoint.get("epoch")
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
                return None
            history_path = logs_dir / "train_history.jsonl"
            if not history_path.is_file():
                return None
            latest = None
            for line in history_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and isinstance(record.get("epoch"), int):
                    latest = record
            if latest is None or latest.get("epoch") != epoch or latest.get("dataset_fingerprint") != fingerprint:
                return None
            generation = latest.get("valid_generation_evaluation")
            if not isinstance(generation, dict):
                return None
            example_count = len(valid_rows)
            exact = generation.get("full_exact_matches")
            if (
                generation.get("scope") != "full"
                or generation.get("full_exact_check_performed") is not True
                or generation.get("examples_evaluated") != example_count
                or generation.get("examples_total") != example_count
                or isinstance(exact, bool)
                or not isinstance(exact, int)
                or not 0 <= exact <= example_count
            ):
                return None
            loss = latest.get("valid_loss")
            if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(float(loss)):
                return None
            vocab = checkpoint.get("tokenizer_vocab")
            if not isinstance(vocab, list) or not vocab:
                return None
            return {
                "checkpoint_sha256": _sha256(checkpoint_path),
                "dataset": str(valid_path),
                "dataset_sha256": _sha256(valid_path),
                "loss": float(loss),
                "exact_matches": exact,
                "examples": example_count,
                "exact_match_ratio": exact / max(1, example_count),
                "tokenizer_kind": (
                    "byte_hybrid" if len(vocab) > ByteTokenizer().vocab_size
                    and vocab[:ByteTokenizer().vocab_size] == ByteTokenizer().id_to_char
                    else "byte" if vocab == ByteTokenizer().id_to_char else "char"
                ),
                "tokenizer_vocab_size": len(vocab),
                "checkpoint_initialization": checkpoint.get("initialization", {}),
                "predictions": [],
                "evaluation_source": "saved_training_history_full_validation",
            }
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError, RuntimeError):
            return None

    def _evaluate(self, checkpoint_path: Path, config_path: Path) -> dict[str, Any]:
        import torch

        from src.ai.native.model import ByteTokenizer, HybridByteTokenizer, TinyCharGRU
        from src.ai.native.train_sft import build_tokenizer, evaluate_loss, read_jsonl

        config = json.loads(config_path.read_text(encoding="utf-8"))
        valid_path = Path(config.get("valid_data", "data/valid.jsonl"))
        if not valid_path.is_absolute():
            valid_path = self.root / valid_path
        train_path = Path(config.get("train_data", "data/train.jsonl"))
        if not train_path.is_absolute():
            train_path = self.root / train_path
        rows = read_jsonl(valid_path)
        train_rows = read_jsonl(train_path) if train_path.is_file() else rows
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        tokenizer = build_tokenizer(
            train_rows,
            retained_vocab=checkpoint["tokenizer_vocab"],
            tokenizer_kind=config.get("tokenizer_kind"),
            hybrid_char_min_frequency=config.get("hybrid_char_min_frequency", 0),
            hybrid_char_max_tokens=config.get("hybrid_char_max_tokens", 0),
        )
        model_config = dict(checkpoint["model_config"])
        model_config["vocab_size"] = tokenizer.vocab_size
        model = TinyCharGRU(**model_config)
        if checkpoint["tokenizer_vocab"] == tokenizer.id_to_char:
            model.load_state_dict(checkpoint["model_state_dict"])
            initialization_report = {"mode": "checkpoint_vocab_match"}
        else:
            from src.ai.native.checkpoint_transfer import transfer_checkpoint
            initialization_report = transfer_checkpoint(
                model,
                tokenizer,
                checkpoint_path,
                expected_attention_io_mode=bool(model_config.get("attention_io_mode", False)),
                freeze_policy=self.freeze_policy,
            )
        model.eval()
        torch.set_num_threads(1)
        loss = float(evaluate_loss(model, rows, tokenizer, batch_size=2))
        exact = 0
        predictions = []
        generate = getattr(model, "generate_cached", None)
        if not callable(generate):
            generate = model.generate
        for row in rows:
            predicted = generate(
                row["prompt"], tokenizer,
                max_new_tokens=max(8, len(tokenizer.encode(row["completion"])) + 2),
            ).strip()
            matched = predicted == row["completion"].strip()
            exact += int(matched)
            predictions.append({"prompt": row["prompt"], "exact_match": matched})
        return {
            "checkpoint_sha256": _sha256(checkpoint_path),
            "dataset": str(valid_path),
            "dataset_sha256": _sha256(valid_path),
            "loss": loss,
            "exact_matches": exact,
            "examples": len(rows),
            "exact_match_ratio": exact / max(1, len(rows)),
            "tokenizer_kind": (
                "byte_hybrid" if isinstance(tokenizer, HybridByteTokenizer)
                else "byte" if isinstance(tokenizer, ByteTokenizer) else "char"
            ),
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "checkpoint_initialization": initialization_report,
            "predictions": predictions[:100],
        }

    def _begin_worker(self, job_id: str) -> dict[str, Any] | None:
        lock = self._lock(job_id)
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            row = self._read(job_id)
            if row.get("state") in {"cancelling", "cancelled"}:
                row.update({
                    "state": "cancelled", "finished_at_unix": time.time(),
                    "error": None, "updated_at_unix": time.time(),
                })
                self._write(job_id, row)
                return None
            if row.get("state") not in {"starting", "running"}:
                raise RuntimeError(f"worker cannot start from state: {row.get('state')}")
            row.update({
                "state": "running", "started_at_unix": row.get("started_at_unix") or time.time(),
                "error": None, "updated_at_unix": time.time(),
            })
            self._write(job_id, row)
            return row
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def run_worker(self, job_id: str) -> dict[str, Any]:
        self.freeze_policy.require_enabled("model.student_training")
        self.freeze_policy.require_enabled("model.weight_mutation")
        row = self._begin_worker(job_id)
        if row is None:
            return self.get(job_id)
        try:
            candidate_dir = Path(row["checkpoint_dir"])
            logs_dir = Path(row["logs_dir"])
            command = [
                sys.executable, "-m", "src.ai.native.train_sft",
                "--config", row["config_path"],
                "--epochs", str(row["epochs"]),
                "--checkpoint-dir", str(candidate_dir),
                "--logs-dir", str(logs_dir),
            ]
            if row.get("initial_checkpoint_sha256"):
                initial_path = Path(row["initial_checkpoint"])
                if not initial_path.is_file() or _sha256(initial_path) != row["initial_checkpoint_sha256"]:
                    raise RuntimeError("active checkpoint changed after this learning job was queued")
                command.extend(["--init-checkpoint", str(initial_path)])
            if row["include_approved_teachers"]:
                command.append("--include-approved-teachers")
            stdout_path = logs_dir / "train_stdout.log"
            stderr_path = logs_dir / "train_stderr.log"
            with stdout_path.open("ab") as stdout_stream, stderr_path.open("ab") as stderr_stream:
                result = subprocess.run(
                    command, cwd=self.root, stdout=stdout_stream, stderr=stderr_stream,
                    timeout=24 * 60 * 60, check=False,
                )
            self.update_job(job_id, process_returncode=result.returncode)
            if result.returncode != 0:
                try:
                    stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                except OSError:
                    stderr_tail = ""
                if result.returncode < 0:
                    signal_number = -result.returncode
                    try:
                        signal_name = signal.Signals(signal_number).name
                    except ValueError:
                        signal_name = f"SIGNAL_{signal_number}"
                    reason = f"training process terminated by signal {signal_name} ({signal_number})"
                else:
                    reason = f"training process failed (exit={result.returncode})"
                raise RuntimeError(f"{reason}: {stderr_tail}")
            candidate_path = Path(row["candidate_checkpoint"])
            if not candidate_path.is_file():
                raise FileNotFoundError("training finished without a candidate checkpoint")
            config_path = Path(row["config_path"])
            candidate_report = self._candidate_report_from_history(
                candidate_path, config_path, logs_dir,
            )
            if candidate_report is None:
                candidate_report = self._evaluate(candidate_path, config_path)
            initial_checkpoint_value = row.get("initial_checkpoint")
            if initial_checkpoint_value:
                initial_checkpoint_path = Path(initial_checkpoint_value)
                if not initial_checkpoint_path.is_file() or _sha256(initial_checkpoint_path) != row.get("initial_checkpoint_sha256"):
                    raise RuntimeError("job's initial checkpoint snapshot is missing or has changed")
                baseline_report = self._evaluate(initial_checkpoint_path, config_path)
                passed = (
                    candidate_report["exact_matches"] >= baseline_report["exact_matches"]
                    and candidate_report["loss"] <= baseline_report["loss"] + 0.02
                )
                gate = "no_exact_match_regression_and_loss_delta_le_0.02"
            else:
                baseline_report = None
                passed = False
                gate = "blocked_no_active_baseline"
            evaluation = {
                "passed": passed,
                "gate": gate,
                "candidate": candidate_report,
                "baseline": baseline_report,
                "evaluated_at_unix": time.time(),
            }
            state = "evaluated" if passed else "blocked"
            updated = self.update_job(
                job_id, state=state, evaluation=evaluation, finished_at_unix=time.time(),
            )
            if passed and row.get("auto_promote"):
                return self.promote(job_id)
            return updated
        except Exception as exc:  # noqa: BLE001 -- worker boundary must persist any training failure.
            failure_updates = {
                "state": "failed",
                "error": f"{type(exc).__name__}: {str(exc)[:2500]}",
                "finished_at_unix": time.time(),
            }
            return self.update_job(job_id, **failure_updates)

    def _require_runtime_stopped(self) -> None:
        lock_path = self.root / "runtime" / "agent.lock"
        if not lock_path.is_file():
            return
        try:
            pid = int(lock_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            raise RuntimeError("resident runtime lock is unreadable; refusing checkpoint mutation") from None
        if self._pid_is_alive(pid):
            raise RuntimeError("stop the resident runtime before promoting or rolling back checkpoints")

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        row = self.get(job_id)
        state = row.get("state")
        if state == "queued":
            return self.update_job(
                job_id, state="cancelled", finished_at_unix=time.time(), error=None,
            )
        if state not in {"starting", "running", "cancelling"}:
            raise RuntimeError(f"job cannot be cancelled from state: {state}")
        row = self.update_job(job_id, state="cancelling")
        pid = row.get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 1:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        return self.refresh_job(job_id)

    def promote(self, job_id: str) -> dict[str, Any]:
        self.freeze_policy.require_enabled("model.student_promotion")
        self._require_runtime_stopped()
        self.freeze_policy.require_enabled("model.weight_mutation")
        lock = self._lock(job_id)
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            with self._active_guard():
                row = self._read(job_id)
                if row.get("state") != "evaluated" or not isinstance(row.get("evaluation"), dict) or row["evaluation"].get("passed") is not True:
                    raise ValueError("promotion requires a passed evaluation")
                candidate = Path(row["candidate_checkpoint"]).resolve()
                if not candidate.is_file():
                    raise FileNotFoundError("candidate checkpoint is missing")
                active = self.active_checkpoint
                current_hash = _sha256(active) if active.is_file() else None
                if current_hash != row.get("initial_checkpoint_sha256"):
                    raise RuntimeError("active checkpoint changed after this learning job was created; refusing stale promotion")
                active.parent.mkdir(parents=True, exist_ok=True)
                previous = None
                if active.exists():
                    previous = self._job_dir(job_id) / "rollback" / "previous.pt"
                    _atomic_copy(active, previous)
                candidate_hash = _sha256(candidate)
                _atomic_copy(candidate, active)
                row.update({
                    "state": "promoted",
                    "promoted_sha256": candidate_hash,
                    "rollback_checkpoint": str(previous) if previous else None,
                    "previous_sha256": _sha256(previous) if previous else None,
                    "promoted_at_unix": time.time(),
                    "updated_at_unix": time.time(),
                })
                self._write(job_id, row)
                return row
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def rollback(self, job_id: str) -> dict[str, Any]:
        self._require_runtime_stopped()
        lock = self._lock(job_id)
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            with self._active_guard():
                row = self._read(job_id)
                if row.get("state") != "promoted":
                    raise ValueError("rollback requires a promoted job")
                active = self.active_checkpoint
                if not active.is_file() or _sha256(active) != row.get("promoted_sha256"):
                    raise RuntimeError("active checkpoint changed after promotion; refusing unsafe rollback")
                previous_value = row.get("rollback_checkpoint")
                if not previous_value:
                    raise RuntimeError("no previous checkpoint exists for rollback")
                previous = Path(previous_value).resolve()
                if not previous.is_file() or _sha256(previous) != row.get("previous_sha256"):
                    raise RuntimeError("rollback checkpoint is missing or has changed")
                _atomic_copy(previous, active)
                row.update({
                    "state": "rolled_back",
                    "rolled_back_at_unix": time.time(),
                    "restored_sha256": _sha256(active),
                    "updated_at_unix": time.time(),
                })
                self._write(job_id, row)
                return row
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] != "_worker":
        raise SystemExit("internal worker invocation only")
    manager = LearningJobManager()
    manager.run_worker(sys.argv[2])


if __name__ == "__main__":
    main()
