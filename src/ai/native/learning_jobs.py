"""Isolated SFT jobs with explicit evaluation, promotion and guarded rollback."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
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
        self.freeze_policy = FeatureFreezeController(self.root / "configs" / "feature_freeze.json")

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
                frozen_data["embedding_dim"] = int(initial_model_config["embedding_dim"])
                frozen_data["hidden_dim"] = int(initial_model_config["hidden_dim"])
                frozen_data["attention_io_mode"] = bool(initial_model_config.get("attention_io_mode", False))
                frozen_config.write_text(
                    json.dumps(frozen_data, ensure_ascii=False, indent=2) + "\\n",
                    encoding="utf-8",
                )
                initial_checkpoint_sha256 = _sha256(initial_checkpoint_snapshot)
        row = {
            "schema_version": self.SCHEMA_VERSION,
            "id": job_id,
            "state": "queued",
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

    def get(self, job_id: str) -> dict[str, Any]:
        return self._read(job_id)

    def list(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        if not self.jobs_dir.is_dir():
            return []
        rows = []
        for directory in sorted(self.jobs_dir.iterdir(), key=lambda item: item.name, reverse=True):
            if directory.is_dir() and (directory / "job.json").is_file():
                try:
                    rows.append(self._read(directory.name))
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
        if row["state"] != "queued":
            raise RuntimeError(f"job cannot start from state: {row['state']}")
        log_path = Path(row["logs_dir"]) / "worker.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-m", "src.ai.native.learning_jobs", "_worker", job_id],
                cwd=self.root,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        return self.update_job(job_id, state="running", pid=child.pid, started_at_unix=time.time())

    def _evaluate(self, checkpoint_path: Path, config_path: Path) -> dict[str, Any]:
        import torch

        from src.ai.native.model import CharTokenizer, TinyCharGRU
        from src.ai.native.train_sft import evaluate_loss, read_jsonl

        config = json.loads(config_path.read_text(encoding="utf-8"))
        valid_path = Path(config.get("valid_data", "data/valid.jsonl"))
        if not valid_path.is_absolute():
            valid_path = self.root / valid_path
        rows = read_jsonl(valid_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        tokenizer = CharTokenizer.from_vocab(checkpoint["tokenizer_vocab"])
        model = TinyCharGRU(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        torch.set_num_threads(1)
        loss = float(evaluate_loss(model, rows, tokenizer, batch_size=2))
        exact = 0
        predictions = []
        for row in rows:
            predicted = model.generate(row["prompt"], tokenizer, max_new_tokens=32).strip()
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
            "predictions": predictions[:100],
        }

    def run_worker(self, job_id: str) -> dict[str, Any]:
        self.freeze_policy.require_enabled("model.student_training")
        self.freeze_policy.require_enabled("model.weight_mutation")
        row = self.get(job_id)
        self.update_job(job_id, state="running", started_at_unix=time.time(), error=None)
        try:
            candidate_dir = Path(row["checkpoint_dir"])
            logs_dir = Path(row["logs_dir"])
            command = [
                sys.executable, "-m", "src.ai.native.train_sft",
                "--config", row["config_path"],
                "--epochs", str(row["epochs"]),
                "--checkpoint-dir", str(candidate_dir),
                "--logs-dir", str(logs_dir),
                "--promote-best",
            ]
            if row.get("initial_checkpoint_sha256"):
                initial_path = Path(row["initial_checkpoint"])
                if not initial_path.is_file() or _sha256(initial_path) != row["initial_checkpoint_sha256"]:
                    raise RuntimeError("active checkpoint changed after this learning job was queued")
                command.extend(["--init-checkpoint", str(initial_path)])
            if row["include_approved_teachers"]:
                command.append("--include-approved-teachers")
            result = subprocess.run(
                command, cwd=self.root, capture_output=True, text=True, timeout=24 * 60 * 60, check=False,
            )
            (logs_dir / "train_stdout.log").write_text(result.stdout[-100000:], encoding="utf-8")
            (logs_dir / "train_stderr.log").write_text(result.stderr[-50000:], encoding="utf-8")
            if result.returncode != 0:
                raise RuntimeError(f"training process failed (exit={result.returncode}): {result.stderr[-1500:]}")
            candidate_path = Path(row["candidate_checkpoint"])
            if not candidate_path.is_file():
                raise FileNotFoundError("training finished without a candidate checkpoint")
            candidate_report = self._evaluate(candidate_path, Path(row["config_path"]))
            initial_checkpoint_value = row.get("initial_checkpoint")
            if initial_checkpoint_value:
                initial_checkpoint_path = Path(initial_checkpoint_value)
                if not initial_checkpoint_path.is_file() or _sha256(initial_checkpoint_path) != row.get("initial_checkpoint_sha256"):
                    raise RuntimeError("job's initial checkpoint snapshot is missing or has changed")
                baseline_report = self._evaluate(initial_checkpoint_path, Path(row["config_path"]))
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
            return self.update_job(
                job_id,
                state="failed",
                error=f"{type(exc).__name__}: {str(exc)[:2500]}",
                finished_at_unix=time.time(),
            )

    def promote(self, job_id: str) -> dict[str, Any]:
        self.freeze_policy.require_enabled("model.student_promotion")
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
