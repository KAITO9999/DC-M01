"""Evidence-aware probability estimates and one-step meta sample weighting.

Correctness probability, hypothesis probability, and learning utility are
separate signals. Correlated repetitions are capped rather than treated as
independent proof. Sample weights are relative loss multipliers, not calibrated
probabilities.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch.func import functional_call


class SourceReliabilityLedger:
    """Beta-posterior source reliability updated only by verified outcomes."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
    ):
        self.path = Path(path) if path is not None else None
        self.prior_alpha = self._positive("prior_alpha", prior_alpha)
        self.prior_beta = self._positive("prior_beta", prior_beta)
        self._lock = threading.RLock()
        self._sources: dict[str, dict[str, Any]] = {}
        if self.path is not None:
            self._load()

    @staticmethod
    def _required_text(name: str, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be non-empty")
        return value.strip()

    @staticmethod
    def _positive(name: str, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a positive finite number")
        result = float(value)
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError(f"{name} must be a positive finite number")
        return result

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load source reliability ledger: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("unsupported source reliability schema")
        self.prior_alpha = self._positive("prior_alpha", payload.get("prior_alpha"))
        self.prior_beta = self._positive("prior_beta", payload.get("prior_beta"))
        sources = payload.get("sources")
        if not isinstance(sources, dict):
            raise ValueError("source reliability sources must be an object")
        for source_id, state in sources.items():
            self._required_text("source_id", source_id)
            if not isinstance(state, dict) or not isinstance(state.get("observations"), dict):
                raise ValueError("invalid source reliability record")
            alpha = self._positive("alpha", state.get("alpha"))
            beta = self._positive("beta", state.get("beta"))
            for observation_id, observation in state["observations"].items():
                self._required_text("observation_id", observation_id)
                if (not isinstance(observation, dict)
                        or not isinstance(observation.get("correct"), bool)):
                    raise ValueError("invalid verified source observation")
                self._required_text("verifier_id", observation.get("verifier_id"))
            self._sources[source_id] = {
                "alpha": alpha,
                "beta": beta,
                "observations": dict(state["observations"]),
            }

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "prior_alpha": self.prior_alpha,
            "prior_beta": self.prior_beta,
            "sources": self._sources,
        }
        fd, temporary = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def snapshot(self, source_id: str) -> dict[str, float | int | str]:
        source_id = self._required_text("source_id", source_id)
        with self._lock:
            state = self._sources.get(source_id)
            alpha = float(state["alpha"]) if state else self.prior_alpha
            beta = float(state["beta"]) if state else self.prior_beta
            count = len(state["observations"]) if state else 0
        total = alpha + beta
        return {
            "source_id": source_id,
            "alpha": alpha,
            "beta": beta,
            "observations": count,
            "probability_correct": alpha / total,
            "variance": (alpha * beta) / (total * total * (total + 1.0)),
        }

    def observe(
        self,
        source_id: str,
        observation_id: str,
        *,
        correct: bool,
        verifier_id: str,
    ) -> dict[str, float | int | str]:
        source_id = self._required_text("source_id", source_id)
        observation_id = self._required_text("observation_id", observation_id)
        verifier_id = self._required_text("verifier_id", verifier_id)
        if not isinstance(correct, bool):
            raise ValueError("correct must be a boolean")
        with self._lock:
            state = self._sources.setdefault(source_id, {
                "alpha": self.prior_alpha,
                "beta": self.prior_beta,
                "observations": {},
            })
            previous = state["observations"].get(observation_id)
            proposed = {"correct": correct, "verifier_id": verifier_id}
            if previous is not None:
                if previous != proposed:
                    raise ValueError("conflicting verified observation id")
                return self.snapshot(source_id)
            previous_alpha, previous_beta = state["alpha"], state["beta"]
            state["observations"][observation_id] = proposed
            state["alpha"] += float(correct)
            state["beta"] += float(not correct)
            try:
                self._save()
            except Exception:
                state["observations"].pop(observation_id, None)
                state["alpha"], state["beta"] = previous_alpha, previous_beta
                if not state["observations"]:
                    self._sources.pop(source_id, None)
                raise
            return self.snapshot(source_id)


class BayesianEvidenceAccumulator:
    """Update a hypothesis probability with capped, correlation-aware log odds."""

    def __init__(self, prior_probability: float = 0.5):
        self.prior_probability = self._probability("prior_probability", prior_probability)
        self._evidence: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _probability(name: str, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be finite and strictly between 0 and 1")
        result = float(value)
        if not math.isfinite(result) or not 0.0 < result < 1.0:
            raise ValueError(f"{name} must be finite and strictly between 0 and 1")
        return result

    def _result(self) -> dict[str, Any]:
        groups: dict[str, list[float]] = {}
        for item in self._evidence.values():
            groups.setdefault(item["correlation_group"], []).append(
                item["log_likelihood_ratio"]
            )
        group_ratios: dict[str, float] = {}
        for group, ratios in groups.items():
            total = sum(ratios)
            cap = max((abs(value) for value in ratios), default=0.0)
            group_ratios[group] = max(-cap, min(cap, total))
        prior_log_odds = math.log(
            self.prior_probability / (1.0 - self.prior_probability)
        )
        log_odds = max(-30.0, min(30.0, prior_log_odds + sum(group_ratios.values())))
        return {
            "prior_probability": self.prior_probability,
            "posterior_probability": 1.0 / (1.0 + math.exp(-log_odds)),
            "log_odds": log_odds,
            "evidence_count": len(self._evidence),
            "independent_groups": len(group_ratios),
            "group_log_likelihood_ratios": dict(sorted(group_ratios.items())),
        }

    def add(
        self,
        *,
        evidence_id: str,
        correlation_group: str,
        support: int,
        source_reliability: float,
    ) -> dict[str, Any]:
        evidence_id = SourceReliabilityLedger._required_text("evidence_id", evidence_id)
        correlation_group = SourceReliabilityLedger._required_text(
            "correlation_group", correlation_group
        )
        if isinstance(support, bool) or support not in (-1, 0, 1):
            raise ValueError("support must be -1, 0, or 1")
        reliability = self._probability("source_reliability", source_reliability)
        log_ratio = (
            int(support) * math.log(reliability / (1.0 - reliability))
            if support else 0.0
        )
        proposed = {
            "correlation_group": correlation_group,
            "support": int(support),
            "source_reliability": reliability,
            "log_likelihood_ratio": log_ratio,
        }
        previous = self._evidence.get(evidence_id)
        if previous is not None:
            if previous != proposed:
                raise ValueError("conflicting evidence id")
            return self._result()
        self._evidence[evidence_id] = proposed
        return self._result()




def evidence_rows_for_training_sample(sample: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read explicit evidence or conservative, verified teacher provenance.

    A teacher record is usable only when its validation passed and contains an
    explicit verifier identity. DC-M-generated consensus artifacts are excluded
    to prevent the model from treating its own aggregation as external evidence.
    """
    if not isinstance(sample, Mapping):
        raise TypeError("training sample must be a mapping")
    explicit = sample.get("evidence")
    if explicit is not None:
        if not isinstance(explicit, list):
            raise ValueError("training sample evidence must be a list")
        return explicit

    provenance = sample.get("teacher_provenance")
    validation = sample.get("validation")
    if not isinstance(provenance, Mapping) or not isinstance(validation, Mapping):
        return []
    teacher_id = provenance.get("teacher_id")
    model_version = provenance.get("model_version")
    verifier_id = validation.get("validator") or validation.get("verifier_id")
    artifact_id = sample.get("teacher_artifact_id")
    if (
        validation.get("status") != "passed"
        or not isinstance(verifier_id, str) or not verifier_id.strip()
        or not isinstance(teacher_id, str) or not teacher_id.strip()
        or teacher_id.startswith("dc-m:")
        or not isinstance(model_version, str) or not model_version.strip()
        or not isinstance(artifact_id, str) or not artifact_id.strip()
    ):
        return []
    return [{
        "evidence_id": artifact_id,
        "source_id": f"{teacher_id.strip()}::{model_version.strip()}",
        "correlation_group": teacher_id.strip(),
        "support": 1,
    }]


def estimate_fast_evidence_weights(
    samples: list[Mapping[str, Any]],
    reliability_ledger: SourceReliabilityLedger,
    *,
    prior_probability: float = 0.5,
    minimum_weight: float = 0.25,
    maximum_weight: float = 2.0,
) -> dict[str, Any]:
    """Assign relative sample weights from source history and independent evidence.

    Each sample is a mapping with an optional evidence list. Each evidence row
    contains evidence_id, source_id, correlation_group, and support (-1
    contradicts the sample label, 0 is neutral, +1 supports it). This path
    performs only ledger lookups and log-odds updates; it does not run model
    forward/backward passes.
    """
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples must be a non-empty list")
    if not isinstance(reliability_ledger, SourceReliabilityLedger):
        raise TypeError("reliability_ledger must be a SourceReliabilityLedger")
    prior = BayesianEvidenceAccumulator._probability(
        "prior_probability", prior_probability
    )
    if (
        isinstance(minimum_weight, bool)
        or isinstance(maximum_weight, bool)
        or not isinstance(minimum_weight, (int, float))
        or not isinstance(maximum_weight, (int, float))
        or not math.isfinite(float(minimum_weight))
        or not math.isfinite(float(maximum_weight))
        or not 0.0 < float(minimum_weight) <= 1.0 <= float(maximum_weight)
    ):
        raise ValueError("weight bounds must satisfy 0 < minimum <= 1 <= maximum")

    probabilities: list[float] = []
    evidence_counts: list[int] = []
    independent_groups: list[int] = []
    missing_source_history = 0
    for index, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise TypeError(f"sample {index} must be a mapping")
        evidence_rows = sample.get("evidence", [])
        if not isinstance(evidence_rows, list):
            raise ValueError(f"sample {index} evidence must be a list")
        belief = BayesianEvidenceAccumulator(prior)
        for item in evidence_rows:
            if not isinstance(item, Mapping):
                raise TypeError(f"sample {index} evidence rows must be mappings")
            source_id = SourceReliabilityLedger._required_text(
                "source_id", item.get("source_id")
            )
            snapshot = reliability_ledger.snapshot(source_id)
            if snapshot["observations"] == 0:
                missing_source_history += 1
            belief.add(
                evidence_id=item.get("evidence_id"),
                correlation_group=item.get("correlation_group"),
                support=item.get("support"),
                source_reliability=float(snapshot["probability_correct"]),
            )
        result = belief._result()
        probabilities.append(float(result["posterior_probability"]))
        evidence_counts.append(int(result["evidence_count"]))
        independent_groups.append(int(result["independent_groups"]))

    weights = _project_weights(
        torch.tensor(probabilities, dtype=torch.float64),
        minimum=float(minimum_weight),
        maximum=float(maximum_weight),
    )
    return {
        "method": "fast_correlation_aware_bayesian_evidence",
        "probabilities": probabilities,
        "weights": weights,
        "mean_probability": sum(probabilities) / len(probabilities),
        "low_confidence_count": sum(value < 0.5 for value in probabilities),
        "evidence_counts": evidence_counts,
        "independent_groups": independent_groups,
        "missing_source_history": missing_source_history,
    }


def _validate_batch(
    name: str,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    if not all(isinstance(value, torch.Tensor) for value in (inputs, targets, mask)):
        raise TypeError(f"{name} batch values must be tensors")
    if inputs.ndim < 2 or targets.ndim != 2 or mask.ndim != 2:
        raise ValueError(f"{name} batch must have [batch, sequence, ...] input and 2D targets/mask")
    if targets.shape != mask.shape or inputs.shape[:2] != targets.shape:
        raise ValueError(f"{name} batch shapes do not align")
    if targets.shape[0] < 1 or targets.shape[1] < 1:
        raise ValueError(f"{name} batch must not be empty")
    if mask.dtype != torch.bool or bool((mask.sum(dim=1) == 0).any().item()):
        raise ValueError(f"{name} mask must select at least one target per sample")
    if targets.dtype != torch.long:
        raise ValueError(f"{name} targets must be torch.long")
    if inputs.device != targets.device or targets.device != mask.device:
        raise ValueError(f"{name} batch tensors must share a device")


def _per_sample_loss(
    model: torch.nn.Module,
    parameters: Mapping[str, torch.Tensor],
    buffers: Mapping[str, torch.Tensor],
    inputs: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    logits = functional_call(model, {**parameters, **buffers}, (inputs,), strict=True)
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError("model output must have [batch, sequence, vocabulary] shape")
    token_losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(targets)
    selected = token_losses * mask.to(dtype=token_losses.dtype)
    return selected.sum(dim=1) / mask.sum(dim=1).to(dtype=selected.dtype)


def _project_weights(
    values: torch.Tensor,
    *,
    minimum: float,
    maximum: float,
) -> list[float]:
    count = int(values.numel())
    if count == 1:
        return [1.0]
    raw = values.detach().to(device="cpu", dtype=torch.float64).tolist()
    low = 0.0
    high = max(1.0, maximum / max(min(raw), 1e-12))
    for _ in range(80):
        scale = (low + high) * 0.5
        total = sum(max(minimum, min(maximum, value * scale)) for value in raw)
        if total < count:
            low = scale
        else:
            high = scale
    projected = [max(minimum, min(maximum, value * high)) for value in raw]
    correction = count / sum(projected)
    projected = [max(minimum, min(maximum, value * correction)) for value in projected]
    return [float(value) for value in projected]


def estimate_meta_sample_weights(
    model: torch.nn.Module,
    train_inputs: torch.Tensor,
    train_targets: torch.Tensor,
    train_mask: torch.Tensor,
    proxy_inputs: torch.Tensor | None,
    proxy_targets: torch.Tensor | None,
    proxy_mask: torch.Tensor | None,
    *,
    inner_learning_rate: float = 1e-4,
    meta_learning_rate: float = 10.0,
    minimum_weight: float = 0.25,
    maximum_weight: float = 2.0,
) -> dict[str, Any]:
    """Estimate per-sample weights through one virtual update and a clean proxy batch.

    The proxy batch must be independently verified and excluded from the
    current training batch. Model parameters are never mutated by this function.
    """
    _validate_batch("training", train_inputs, train_targets, train_mask)
    count = int(train_inputs.shape[0])
    uniform = [1.0] * count
    if proxy_inputs is None and proxy_targets is None and proxy_mask is None:
        return {
            "used": False,
            "reason": "verified_proxy_unavailable",
            "weights": uniform,
            "baseline_meta_loss": None,
            "weighted_meta_loss": None,
            "meta_improvement": 0.0,
        }
    if any(value is None for value in (proxy_inputs, proxy_targets, proxy_mask)):
        raise ValueError("proxy inputs, targets, and mask must be provided together")
    _validate_batch("proxy", proxy_inputs, proxy_targets, proxy_mask)

    for label, value in (
        ("inner learning rate", inner_learning_rate),
        ("meta learning rate", meta_learning_rate),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(f"{label} must be positive and finite")
    if (
        isinstance(minimum_weight, bool)
        or isinstance(maximum_weight, bool)
        or not math.isfinite(float(minimum_weight))
        or not math.isfinite(float(maximum_weight))
        or not 0.0 < float(minimum_weight) <= 1.0 <= float(maximum_weight)
    ):
        raise ValueError("weight bounds must satisfy 0 < minimum <= 1 <= maximum")
    if train_inputs.device != proxy_inputs.device:
        raise ValueError("training and proxy batches must share a device")

    named_parameters = dict(model.named_parameters())
    if not named_parameters:
        return {
            "used": False,
            "reason": "model_has_no_trainable_parameters",
            "weights": uniform,
            "baseline_meta_loss": None,
            "weighted_meta_loss": None,
            "meta_improvement": 0.0,
        }
    parameters = {name: value for name, value in named_parameters.items()}
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    parameter_values = tuple(parameters.values())
    if not all(value.requires_grad for value in parameter_values):
        raise ValueError("all model parameters must require gradients for meta weighting")
    parameter_reference = parameter_values[0]
    if train_inputs.device != parameter_reference.device:
        raise ValueError("model and batch tensors must share a device")

    uniform_tensor = torch.full(
        (count,),
        1.0 / count,
        dtype=parameter_reference.dtype,
        device=parameter_reference.device,
    )

    def virtual_step(
        weights: torch.Tensor,
        *,
        create_graph: bool,
    ) -> dict[str, torch.Tensor]:
        per_sample_losses = _per_sample_loss(
            model, parameters, buffers, train_inputs, train_targets, train_mask
        )
        if not bool(torch.isfinite(per_sample_losses).all().item()):
            raise FloatingPointError("training sample losses are not finite")
        inner_loss = torch.sum(per_sample_losses * weights)
        gradients = torch.autograd.grad(
            inner_loss,
            parameter_values,
            create_graph=create_graph,
            allow_unused=True,
        )
        return {
            name: value - float(inner_learning_rate) * gradient
            if gradient is not None else value
            for (name, value), gradient in zip(parameters.items(), gradients)
        }

    baseline_fast = virtual_step(uniform_tensor, create_graph=False)
    with torch.no_grad():
        baseline_losses = _per_sample_loss(
            model, baseline_fast, buffers, proxy_inputs, proxy_targets, proxy_mask
        )
        if not bool(torch.isfinite(baseline_losses).all().item()):
            raise FloatingPointError("baseline proxy losses are not finite")
        baseline_meta_loss = float(baseline_losses.mean().item())

    if count < 2:
        return {
            "used": False,
            "reason": "single_training_sample",
            "weights": uniform,
            "baseline_meta_loss": baseline_meta_loss,
            "weighted_meta_loss": baseline_meta_loss,
            "meta_improvement": 0.0,
        }

    weight_logits = torch.zeros(
        count,
        dtype=parameter_reference.dtype,
        device=parameter_reference.device,
        requires_grad=True,
    )
    differentiable_weights = torch.softmax(weight_logits, dim=0)
    differentiable_fast = virtual_step(differentiable_weights, create_graph=True)
    proxy_losses = _per_sample_loss(
        model, differentiable_fast, buffers, proxy_inputs, proxy_targets, proxy_mask
    )
    if not bool(torch.isfinite(proxy_losses).all().item()):
        raise FloatingPointError("meta proxy losses are not finite")
    meta_loss = proxy_losses.mean()
    meta_gradient = torch.autograd.grad(meta_loss, weight_logits)[0]
    updated_logits = (
        weight_logits - float(meta_learning_rate) * meta_gradient
    ).detach()
    candidate_weights = torch.softmax(updated_logits, dim=0) * count
    candidate = _project_weights(
        candidate_weights,
        minimum=float(minimum_weight),
        maximum=float(maximum_weight),
    )
    candidate_tensor = torch.tensor(
        candidate,
        dtype=parameter_reference.dtype,
        device=parameter_reference.device,
    )
    candidate_fast = virtual_step(candidate_tensor / count, create_graph=False)
    with torch.no_grad():
        candidate_losses = _per_sample_loss(
            model, candidate_fast, buffers, proxy_inputs, proxy_targets, proxy_mask
        )
        if not bool(torch.isfinite(candidate_losses).all().item()):
            raise FloatingPointError("weighted proxy losses are not finite")
        candidate_meta_loss = float(candidate_losses.mean().item())

    improvement = baseline_meta_loss - candidate_meta_loss
    accepted = math.isfinite(candidate_meta_loss) and improvement > 1e-10
    return {
        "used": accepted,
        "reason": "meta_objective_improved" if accepted else "no_meta_improvement",
        "weights": candidate if accepted else uniform,
        "baseline_meta_loss": baseline_meta_loss,
        "weighted_meta_loss": candidate_meta_loss if accepted else baseline_meta_loss,
        "candidate_meta_loss": candidate_meta_loss,
        "meta_improvement": max(0.0, improvement) if accepted else 0.0,
    }
