"""Conservative, correction-driven online fine-tuning for the active TinyCharGRU.

This is supervised online adaptation from an explicit user correction, not
self-generated truth or autonomous general-purpose learning.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.ai.native.model import EOS_ID, SEP_ID, CharTokenizer, TinyCharGRU
from src.foundations.learning.evidence_weighting import estimate_meta_sample_weights
from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.qat import pack_model_state_dict


class OnlineLearningController:
    def __init__(
        self,
        model: TinyCharGRU,
        tokenizer: CharTokenizer,
        checkpoint_path: str | Path,
        *,
        learning_rate: float = 1e-4,
        max_gradient_norm: float = 0.5,
        freeze_policy: FeatureFreezeController | None = None,
    ):
        if not math.isfinite(learning_rate) or not 0.0 < learning_rate <= 1e-3:
            raise ValueError("learning_rate must be in (0, 1e-3]")
        if not math.isfinite(max_gradient_norm) or not 0.0 < max_gradient_norm <= 1.0:
            raise ValueError("max_gradient_norm must be in (0, 1]")
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint_path = Path(checkpoint_path)
        self.learning_rate = float(learning_rate)
        self.max_gradient_norm = float(max_gradient_norm)
        self.updates = 0
        self.freeze_policy = freeze_policy or FeatureFreezeController()

    def learn(
        self, prompt: str, correction: str, *, learning_weight: float = 1.0,
        replay_examples: list[dict[str, str]] | None = None,
        verified_meta_examples: list[dict[str, str]] | None = None,
        evidence_weights: list[float] | None = None,
    ) -> dict[str, Any]:
        self.freeze_policy.require_enabled("model.student_training")
        self.freeze_policy.require_enabled("model.weight_mutation")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if not isinstance(correction, str) or not correction.strip():
            raise ValueError("correction must be non-empty")
        prompt, correction = prompt.strip(), correction.strip()
        if not math.isfinite(learning_weight) or not 1.0 <= learning_weight <= 1.5:
            raise ValueError("learning_weight must be finite and in [1.0, 1.5]")
        unknown = [char for char in correction if char not in self.tokenizer.char_to_id]
        if unknown:
            raise ValueError("correction contains characters outside the active tokenizer vocabulary")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError("active checkpoint is missing")

        examples = [{"prompt": prompt, "completion": correction}]
        seen = {(prompt, correction)}
        for row in replay_examples or []:
            if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
                raise TypeError("replay examples must contain string prompt/completion fields")
            replay_prompt, replay_completion = row["prompt"].strip(), row["completion"].strip()
            if not replay_prompt or not replay_completion or (replay_prompt, replay_completion) in seen:
                continue
            if any(char not in self.tokenizer.char_to_id for char in replay_completion):
                continue
            seen.add((replay_prompt, replay_completion))
            examples.append({"prompt": replay_prompt, "completion": replay_completion})
        def encode_batch(rows: list[dict[str, str]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            encoded = []
            for row in rows:
                prefix_ids = self.tokenizer.encode(row["prompt"]) + [SEP_ID]
                completion_ids = self.tokenizer.encode(row["completion"]) + [EOS_ID]
                sequence = prefix_ids + completion_ids
                encoded.append((sequence[:-1], sequence[1:], len(prefix_ids) - 1))
            max_len = max(len(item[0]) for item in encoded)
            batch_inputs = torch.zeros((len(encoded), max_len), dtype=torch.long)
            batch_targets = torch.zeros((len(encoded), max_len), dtype=torch.long)
            batch_mask = torch.zeros((len(encoded), max_len), dtype=torch.bool)
            for index, (input_ids, target_ids, first_completion_target) in enumerate(encoded):
                length = len(input_ids)
                batch_inputs[index, :length] = torch.tensor(input_ids, dtype=torch.long)
                batch_targets[index, :length] = torch.tensor(target_ids, dtype=torch.long)
                batch_mask[index, first_completion_target:length] = True
            return batch_inputs, batch_targets, batch_mask

        inputs, targets, completion_mask = encode_batch(examples)
        meta_examples: list[dict[str, str]] = []
        meta_seen = set(seen)
        if verified_meta_examples is not None and not isinstance(verified_meta_examples, list):
            raise ValueError("verified_meta_examples must be a list")
        for row in verified_meta_examples or []:
            if (not isinstance(row, dict)
                    or not isinstance(row.get("prompt"), str)
                    or not isinstance(row.get("completion"), str)):
                raise TypeError("verified meta examples must contain string prompt/completion fields")
            meta_prompt, meta_completion = row["prompt"].strip(), row["completion"].strip()
            key = (meta_prompt, meta_completion)
            if not meta_prompt or not meta_completion or key in meta_seen:
                continue
            if any(char not in self.tokenizer.char_to_id for char in meta_completion):
                continue
            meta_seen.add(key)
            meta_examples.append({"prompt": meta_prompt, "completion": meta_completion})

        meta_batch = encode_batch(meta_examples) if meta_examples else None
        if evidence_weights is not None and verified_meta_examples:
            raise ValueError("evidence_weights and verified_meta_examples are mutually exclusive")
        if evidence_weights is not None:
            if not isinstance(evidence_weights, list) or len(evidence_weights) != len(examples):
                raise ValueError("evidence_weights must contain one weight per training example")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.25 <= float(value) <= 2.0
                for value in evidence_weights
            ):
                raise ValueError("evidence_weights must be finite values in [0.25, 2.0]")
            if abs(sum(float(value) for value in evidence_weights) / len(evidence_weights) - 1.0) > 1e-4:
                raise ValueError("evidence_weights must have a mean of 1.0")
        before = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        effective_learning_rate = self.learning_rate * float(learning_weight)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=effective_learning_rate)
        self.model.train()
        sample_weighting: dict[str, Any] = {
            "used": False,
            "reason": "verified_proxy_unavailable",
            "method": "one_step_verified_proxy_meta_update",
            "verified_meta_examples": len(meta_examples),
            "weights": [1.0] * len(examples),
            "baseline_meta_loss": None,
            "weighted_meta_loss": None,
            "meta_improvement": 0.0,
        }
        try:
            sample_weights = None
            if evidence_weights is not None:
                sample_weights = [float(value) for value in evidence_weights]
                sample_weighting.update({
                    "used": True,
                    "reason": "fast_evidence_weights_supplied",
                    "method": "fast_correlation_aware_bayesian_evidence",
                    "weights": sample_weights,
                })
            elif meta_batch is not None:
                sample_weighting.update(estimate_meta_sample_weights(
                    self.model,
                    inputs, targets, completion_mask,
                    *meta_batch,
                    inner_learning_rate=effective_learning_rate,
                    meta_learning_rate=10000.0,
                ))
                sample_weighting["method"] = "one_step_verified_proxy_meta_update"
                sample_weighting["verified_meta_examples"] = len(meta_examples)
                if sample_weighting["used"]:
                    sample_weights = sample_weighting["weights"]

            logits = self.model(inputs)
            if sample_weights is None:
                loss = F.cross_entropy(logits[completion_mask], targets[completion_mask])
            else:
                token_losses = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    reduction="none",
                ).reshape_as(targets)
                per_example_loss = (
                    (token_losses * completion_mask.to(dtype=token_losses.dtype)).sum(dim=1)
                    / completion_mask.sum(dim=1).clamp_min(1).to(dtype=token_losses.dtype)
                )
                weight_tensor = torch.tensor(
                    sample_weights, dtype=per_example_loss.dtype, device=per_example_loss.device
                )
                loss = (per_example_loss * weight_tensor).mean()
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("online learning loss is not finite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_gradient_norm)
            if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all().item())
                   for parameter in self.model.parameters()):
                raise FloatingPointError("online learning gradient is not finite")
            optimizer.step()
            if any(not bool(torch.isfinite(parameter).all().item()) for parameter in self.model.parameters()):
                raise FloatingPointError("online learning produced non-finite weights")

            checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            if checkpoint.get("tokenizer_vocab") != self.tokenizer.id_to_char:
                raise ValueError("active checkpoint tokenizer changed during runtime")
            next_updates = self.updates + 1
            previous = checkpoint.get("online_learning", {})
            checkpoint.pop("optimizer_state_dict", None)
            checkpoint["model_state_dict"] = {key: value.detach().cpu().clone()
                                                for key, value in self.model.state_dict().items()}
            previous_qat = checkpoint.get("tq4_state_dict", {})
            qat_group_size = previous_qat.get("group_size", 256) if isinstance(previous_qat, dict) else 256
            checkpoint["tq4_state_dict"] = pack_model_state_dict(
                checkpoint["model_state_dict"], group_size=int(qat_group_size)
            )
            checkpoint["online_learning"] = {
                "updates": int(previous.get("updates", 0)) + 1,
                "learning_rate": self.learning_rate,
                "effective_learning_rate": effective_learning_rate,
                "last_learning_weight": float(learning_weight),
                "last_loss": float(loss.detach().item()),
                "last_update_kind": "verified_self_reflection_with_replay",
                "replay_examples": len(examples) - 1,
                "last_sample_weighting": {
                    "method": sample_weighting["method"],
                    "used": bool(sample_weighting["used"]),
                    "reason": sample_weighting["reason"],
                    "verified_meta_examples": int(sample_weighting["verified_meta_examples"]),
                    "weights": [float(value) for value in sample_weighting["weights"]],
                    "baseline_meta_loss": sample_weighting["baseline_meta_loss"],
                    "weighted_meta_loss": sample_weighting["weighted_meta_loss"],
                    "meta_improvement": float(sample_weighting["meta_improvement"]),
                },
            }
            temporary = self.checkpoint_path.with_suffix(self.checkpoint_path.suffix + ".online.tmp")
            try:
                torch.save(checkpoint, temporary)
                os.replace(temporary, self.checkpoint_path)
            finally:
                if temporary.exists():
                    temporary.unlink()
            inference_export: dict[str, Any] = {"status": "not_configured"}
            export_path = self.checkpoint_path.with_suffix(".numpy.npz")
            if export_path.is_file():
                try:
                    from src.ai.native.numpy_infer import (
                        _file_sha256,
                        export_checkpoint,
                    )
                    export_checkpoint(self.checkpoint_path, export_path)
                    inference_export = {
                        "status": "refreshed",
                        "path": str(export_path),
                        "source_sha256": _file_sha256(self.checkpoint_path),
                    }
                except Exception as export_error:  # noqa: BLE001 - checkpoint is already committed; inference fails closed.
                    inference_export = {
                        "status": "refresh_failed",
                        "path": str(export_path),
                        "error": type(export_error).__name__,
                    }
            self.updates = next_updates
            self.model.eval()
            return {"updated": True, "loss": float(loss.detach().item()), "updates_this_session": self.updates,
                    "learning_weight": float(learning_weight),
                    "effective_learning_rate": effective_learning_rate,
                    "replay_examples": len(examples) - 1,
                    "verified_meta_examples": len(meta_examples),
                    "sample_weighting": sample_weighting,
                    "inference_export": inference_export,
                    "checkpoint": str(self.checkpoint_path)}
        except Exception:
            self.model.load_state_dict(before)
            self.model.eval()
            raise
