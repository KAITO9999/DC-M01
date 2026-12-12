"""Memory-resident effective-neuron state and sparse/dense execution policies."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping
from enum import IntEnum
from typing import Any

import numpy as np


class NeuronState(IntEnum):
    DORMANT = 0
    ACTIVE = 1
    PARTIAL = 2
    SUPPRESSED = 3


class EffectiveNeuronRuntime:
    """CPU reference runtime for a typed, memory-resident neuron address space.

    Logical neuron IDs are contiguous integers. Mutable state is stored in
    structure-of-arrays form and graph connectivity in CSR form. The runtime
    owns host-process arrays; it does not claim physical cache/DRAM pinning or
    accelerator residency.
    """

    STORAGE_LAYOUT = "structure_of_arrays_csr"
    LOGICAL_ADDRESS_SPACE = "contiguous_integer_ids"
    MEMORY_OWNER = "HOST_PROCESS_MEMORY"

    def __init__(
        self,
        neuron_count: int,
        connections: Iterable[tuple[int, int, float]] = (),
        *,
        bias: float | Iterable[float] = 0.0,
        thresholds: float | Iterable[float] | None = None,
        activation_threshold: float = 0.1,
        activation_epsilon: float = 1e-6,
        dense_cutover: float = 0.25,
    ) -> None:
        if isinstance(neuron_count, bool) or not isinstance(neuron_count, int) or neuron_count < 1:
            raise ValueError("neuron_count must be an integer >= 1")
        if neuron_count > np.iinfo(np.int32).max:
            raise ValueError("neuron_count exceeds the supported int32 address space")
        self.neuron_count = neuron_count
        try:
            from src.rust_core import RustControlCore
            self._native_core = RustControlCore()
        except (ImportError, OSError):
            self._native_core = None
        self.activation_epsilon = self._finite_non_negative(activation_epsilon, "activation_epsilon")
        self.dense_cutover = self._probability(dense_cutover, "dense_cutover")
        self.activations_array = np.zeros(neuron_count, dtype=np.float32)
        self.potentials_array = np.zeros(neuron_count, dtype=np.float32)
        self.bias_array = self._parameter_array(bias, "bias")
        threshold_source = activation_threshold if thresholds is None else thresholds
        self.threshold_array = self._parameter_array(threshold_source, "thresholds")
        if np.any(self.threshold_array < 0):
            raise ValueError("thresholds must be non-negative")
        self.state_array = np.full(neuron_count, NeuronState.DORMANT, dtype=np.uint8)
        self._state_counts = np.zeros(len(NeuronState), dtype=np.int64)
        self._state_counts[NeuronState.DORMANT] = neuron_count
        self._suppressed = np.zeros(neuron_count, dtype=np.bool_)
        self._suppressed_ids = np.empty(0, dtype=np.int32)
        self._pending_frontier = np.empty(0, dtype=np.int32)
        self.topology_version = 0
        self.state_version = 0
        self.edge_offsets = np.zeros(neuron_count + 1, dtype=np.int64)
        self.edge_targets = np.empty(0, dtype=np.int32)
        self.edge_weights = np.empty(0, dtype=np.float32)
        self.set_connections(connections, increment_version=False)

    @staticmethod
    def _finite_non_negative(value: float, name: str) -> float:
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        return result

    @staticmethod
    def _probability(value: float, name: str) -> float:
        result = float(value)
        if not math.isfinite(result) or not 0.0 <= result <= 1.0:
            raise ValueError(f"{name} must be finite and within [0, 1]")
        return result

    def _parameter_array(self, values: float | Iterable[float], name: str) -> np.ndarray:
        if np.isscalar(values):
            scalar = float(values)
            if not math.isfinite(scalar):
                raise ValueError(f"{name} must contain only finite values")
            result = np.full(self.neuron_count, scalar, dtype=np.float32)
            if not np.isfinite(result).all():
                raise ValueError(f"{name} exceeds the supported float32 range")
            return result
        result = np.asarray(list(values), dtype=np.float32)
        if result.ndim != 1 or result.size != self.neuron_count:
            raise ValueError(f"{name} must contain exactly neuron_count values")
        if not np.isfinite(result).all():
            raise ValueError(f"{name} must contain only finite float32 values")
        return np.ascontiguousarray(result)

    def set_connections(
        self,
        connections: Iterable[tuple[int, int, float]],
        *,
        increment_version: bool = True,
    ) -> None:
        rows: list[tuple[int, int, float]] = []
        for position, connection in enumerate(connections):
            try:
                source, target, weight = connection
            except (TypeError, ValueError) as exc:
                raise ValueError(f"connection {position} must be (source, target, weight)") from exc
            if (isinstance(source, bool) or not isinstance(source, (int, np.integer))
                    or isinstance(target, bool) or not isinstance(target, (int, np.integer))):
                raise TypeError(f"connection {position} endpoints must be integer neuron IDs")
            source_id, target_id = int(source), int(target)
            if not 0 <= source_id < self.neuron_count or not 0 <= target_id < self.neuron_count:
                raise ValueError(f"connection {position} references an out-of-range neuron ID")
            numeric_weight = float(weight)
            if not math.isfinite(numeric_weight):
                raise ValueError(f"connection {position} weight must be finite")
            rows.append((source_id, target_id, numeric_weight))

        rows.sort(key=lambda row: row[0])
        counts = np.zeros(self.neuron_count, dtype=np.int64)
        for source, _, _ in rows:
            counts[source] += 1
        offsets = np.empty(self.neuron_count + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        targets = np.fromiter((row[1] for row in rows), dtype=np.int32, count=len(rows))
        weights = np.fromiter((row[2] for row in rows), dtype=np.float32, count=len(rows))
        if not np.isfinite(weights).all():
            raise ValueError("connection weights exceed the supported finite float32 range")
        self.edge_offsets = offsets
        self.edge_targets = targets
        self.edge_weights = weights
        if increment_version:
            self.topology_version += 1

    def _set_states(self, neuron_ids: np.ndarray, state: int | np.ndarray) -> None:
        if neuron_ids.size == 0:
            return
        old_counts = np.bincount(self.state_array[neuron_ids], minlength=len(NeuronState))
        self._state_counts -= old_counts
        new_states = np.asarray(state, dtype=np.uint8)
        if new_states.ndim == 0:
            new_states = np.full(neuron_ids.size, int(new_states), dtype=np.uint8)
        if new_states.size != neuron_ids.size or np.any(new_states >= len(NeuronState)):
            raise ValueError("new neuron states must match the selected IDs and be valid")
        self._state_counts += np.bincount(new_states, minlength=len(NeuronState))
        self.state_array[neuron_ids] = new_states

    def reset_state(self) -> None:
        suppressed_count = int(self._state_counts[NeuronState.SUPPRESSED])
        self.activations_array.fill(0.0)
        self.potentials_array.fill(0.0)
        self.state_array.fill(NeuronState.DORMANT)
        self.state_array[self._suppressed_ids] = NeuronState.SUPPRESSED
        self._state_counts.fill(0)
        self._state_counts[NeuronState.DORMANT] = self.neuron_count - suppressed_count
        self._state_counts[NeuronState.SUPPRESSED] = suppressed_count
        self._pending_frontier = np.empty(0, dtype=np.int32)
        self.state_version += 1

    def suppress(self, neuron_ids: Iterable[int]) -> None:
        ids = self._validate_ids(neuron_ids)
        self._suppressed[ids] = True
        self._suppressed_ids = np.union1d(self._suppressed_ids, ids).astype(np.int32, copy=False)
        self.activations_array[ids] = 0.0
        self.potentials_array[ids] = 0.0
        self._set_states(ids, NeuronState.SUPPRESSED)
        if self._pending_frontier.size:
            self._pending_frontier = self._pending_frontier[~self._suppressed[self._pending_frontier]]
        self.state_version += 1

    def unsuppress(self, neuron_ids: Iterable[int]) -> None:
        ids = self._validate_ids(neuron_ids)
        ids = ids[self._suppressed[ids]]
        if ids.size == 0:
            return
        self._suppressed[ids] = False
        self._suppressed_ids = np.setdiff1d(self._suppressed_ids, ids, assume_unique=True).astype(np.int32, copy=False)
        self._set_states(ids, NeuronState.DORMANT)
        self.state_version += 1

    def _validate_ids(self, neuron_ids: Iterable[int]) -> np.ndarray:
        values = list(neuron_ids)
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in values):
            raise TypeError("neuron_ids must contain integers")
        ids = np.asarray(values, dtype=np.int64)
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.neuron_count):
            raise ValueError("neuron_ids contains an out-of-range ID")
        return np.unique(ids).astype(np.int32, copy=False)

    def _merge_inputs(self, inputs: Mapping[int, float] | None) -> int:
        if inputs is None:
            return 0
        if not isinstance(inputs, Mapping):
            raise TypeError("inputs must map neuron IDs to finite activation values")
        activated: list[int] = []
        for neuron_id, raw_value in inputs.items():
            if isinstance(neuron_id, bool) or not isinstance(neuron_id, (int, np.integer)):
                raise TypeError("input neuron IDs must be integers")
            index = int(neuron_id)
            if not 0 <= index < self.neuron_count:
                raise ValueError(f"input references out-of-range neuron ID: {index}")
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError("input activation values must be finite")
            stored_value = np.float32(value)
            if not np.isfinite(stored_value):
                raise ValueError("input activation exceeds the supported float32 range")
            if self._suppressed[index]:
                continue
            self.activations_array[index] = stored_value
            self.potentials_array[index] = 0.0
            activated.append(index)
        if activated:
            activated_ids = np.asarray(activated, dtype=np.int32)
            self._set_states(activated_ids, NeuronState.ACTIVE)
            merged = np.concatenate((self._pending_frontier, activated_ids))
            self._pending_frontier = np.unique(merged).astype(np.int32, copy=False)
        return len(activated)

    def _propagate(self, active_ids: np.ndarray) -> tuple[int, int, np.ndarray, int]:
        if active_ids.size == 0:
            return 0, 0, np.empty(0, dtype=np.int32), 0
        if self._native_core is not None and self._native_core.effective_neuron_available:
            next_buffer = np.empty(self.neuron_count, dtype=np.int32)
            native = self._native_core.effective_neuron_propagate_into(
                active_ids=np.ascontiguousarray(active_ids, dtype=np.int32),
                edge_offsets=self.edge_offsets,
                edge_targets=self.edge_targets,
                edge_weights=self.edge_weights,
                activations=self.activations_array,
                potentials=self.potentials_array,
                bias=self.bias_array,
                thresholds=self.threshold_array,
                suppressed=self._suppressed.view(np.uint8),
                states=self.state_array,
                state_counts=self._state_counts,
                next_active=next_buffer,
            )
            if native is not None:
                count = native["next_count"]
                return (
                    native["edge_visits"],
                    native["candidate_count"],
                    next_buffer[:count],
                    native["partial_count"],
                )
        return self._propagate_numpy(active_ids)

    def _propagate_numpy(self, active_ids: np.ndarray) -> tuple[int, int, np.ndarray, int]:
        if active_ids.size == 0:
            return 0, 0, np.empty(0, dtype=np.int32), 0
        degrees = self.edge_offsets[active_ids + 1] - self.edge_offsets[active_ids]
        has_edges = degrees > 0
        if not np.any(has_edges):
            return 0, 0, np.empty(0, dtype=np.int32), 0
        sources = active_ids[has_edges]
        source_degrees = degrees[has_edges]
        edge_count = int(source_degrees.sum())
        segment_starts = np.cumsum(source_degrees, dtype=np.int64) - source_degrees
        edge_ids = (
            np.repeat(self.edge_offsets[sources], source_degrees)
            + np.arange(edge_count, dtype=np.int64)
            - np.repeat(segment_starts, source_degrees)
        )
        repeated_sources = np.repeat(sources, source_degrees)
        targets = self.edge_targets[edge_ids]
        contributions = self.activations_array[repeated_sources] * self.edge_weights[edge_ids]
        unique_targets, inverse = np.unique(targets, return_inverse=True)
        accumulated = np.bincount(inverse, weights=contributions, minlength=unique_targets.size).astype(np.float32)
        allowed = ~self._suppressed[unique_targets]
        if np.any(~allowed):
            blocked = unique_targets[~allowed]
            self.potentials_array[blocked] = 0.0
            self.activations_array[blocked] = 0.0
            self._set_states(blocked, NeuronState.SUPPRESSED)
        candidates = unique_targets[allowed]
        if candidates.size == 0:
            return int(edge_ids.size), int(unique_targets.size), np.empty(0, dtype=np.int32), 0
        current_values = self.potentials_array[candidates] + accumulated[allowed]
        activated_values = np.tanh(current_values + self.bias_array[candidates]).astype(np.float32)
        magnitude = np.abs(activated_values)
        fired = (magnitude >= self.threshold_array[candidates]) & (magnitude > self.activation_epsilon)
        partial = (~fired) & (magnitude > self.activation_epsilon)
        if not np.isfinite(activated_values).all() or not np.isfinite(current_values).all():
            raise FloatingPointError("neuron propagation produced a non-finite state")
        self.activations_array[candidates] = activated_values
        self.potentials_array[candidates] = np.where(partial, current_values, 0.0)
        new_states = np.full(candidates.size, NeuronState.DORMANT, dtype=np.uint8)
        new_states[partial] = NeuronState.PARTIAL
        new_states[fired] = NeuronState.ACTIVE
        self._set_states(candidates, new_states)
        self.potentials_array[candidates[fired]] = 0.0
        next_active = candidates[fired].astype(np.int32, copy=False)
        return int(edge_ids.size), int(candidates.size), next_active, int(np.count_nonzero(partial))

    def run(
        self,
        inputs: Mapping[int, float] | None = None,
        *,
        max_steps: int = 32,
        scheduler: str = "auto",
        reset_state: bool = True,
    ) -> dict[str, Any]:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")
        if scheduler not in {"event", "dense", "auto"}:
            raise ValueError("scheduler must be event, dense, or auto")
        if reset_state:
            self.reset_state()
        pending_before = int(self._pending_frontier.size)
        input_count = self._merge_inputs(inputs)
        initial_active_count = int(self._pending_frontier.size)
        steps = 0
        total_edges = 0
        total_scans = 0
        full_state_scans = 0
        total_candidates = 0
        total_activated = 0
        total_partial = 0
        scheduler_counts = {"event": 0, "dense": 0}
        active_history: list[int] = []

        while self._pending_frontier.size and steps < max_steps:
            frontier = self._pending_frontier
            density = frontier.size / self.neuron_count
            selected = "dense" if scheduler == "dense" or (scheduler == "auto" and density >= self.dense_cutover) else "event"
            scheduler_counts[selected] += 1
            if selected == "dense":
                active_ids = np.flatnonzero(self.state_array == NeuronState.ACTIVE).astype(np.int32, copy=False)
                total_scans += self.neuron_count
                full_state_scans += 1
            else:
                active_ids = frontier
                total_scans += int(frontier.size)
            active_history.append(int(active_ids.size))
            self._set_states(active_ids, NeuronState.DORMANT)
            edge_count, candidate_count, next_active, partial_count = self._propagate(active_ids)
            total_edges += edge_count
            total_candidates += candidate_count
            total_activated += int(next_active.size)
            total_partial += partial_count
            self._pending_frontier = next_active
            steps += 1

        self.state_version += 1
        state_counts = self._state_counts
        pending_count = int(self._pending_frontier.size)
        return {
            "status": "step_limit_reached" if pending_count else "completed",
            "scheduler": scheduler,
            "steps": steps,
            "initial_active_count": initial_active_count,
            "pending_active_before_run": pending_before,
            "input_activation_count": input_count,
            "pending_neuron_count": pending_count,
            "active_density": pending_count / self.neuron_count,
            "active_history": active_history,
            "scheduler_counts": scheduler_counts,
            "total_neuron_scans": total_scans,
            "full_state_scans": full_state_scans,
            "total_edge_visits": total_edges,
            "total_candidate_neurons": total_candidates,
            "total_activated_neurons": total_activated,
            "total_partial_updates": total_partial,
            "partial_neuron_count": int(state_counts[NeuronState.PARTIAL]),
            "dormant_neuron_count": int(state_counts[NeuronState.DORMANT]),
            "suppressed_neuron_count": int(state_counts[NeuronState.SUPPRESSED]),
            "state_counts": {state.name: int(state_counts[state]) for state in NeuronState},
            "state_version": self.state_version,
            "topology_version": self.topology_version,
            "memory_owner": self.MEMORY_OWNER,
            "resident_bytes": self.resident_bytes,
            "accelerator_dispatch_verified": False,
        }

    def _topology_fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(str(self.neuron_count).encode("ascii"))
        digest.update(repr(self.activation_epsilon).encode("ascii"))
        for array in (self.bias_array, self.threshold_array, self.edge_offsets,
                      self.edge_targets, self.edge_weights):
            digest.update(str(array.dtype).encode("ascii"))
            digest.update(repr(array.shape).encode("ascii"))
            digest.update(array.tobytes(order="C"))
        return digest.hexdigest()

    def state_dict(self) -> dict[str, Any]:
        """Return a detached snapshot of mutable runtime state."""
        return {
            "schema_version": 1,
            "topology_fingerprint": self._topology_fingerprint(),
            "topology_version": int(self.topology_version),
            "state_version": int(self.state_version),
            "activations": self.activations_array.copy(),
            "potentials": self.potentials_array.copy(),
            "states": self.state_array.copy(),
            "suppressed_mask": self._suppressed.copy(),
            "suppressed_ids": self._suppressed_ids.copy(),
            "pending_frontier": self._pending_frontier.copy(),
        }

    def load_state_dict(self, snapshot: Mapping[str, Any]) -> None:
        """Restore mutable state only after validating the complete snapshot."""
        if not isinstance(snapshot, Mapping):
            raise TypeError("snapshot must be a mapping")
        schema_version = snapshot.get("schema_version")
        if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version != 1:
            raise ValueError("unsupported effective-neuron snapshot schema")
        if snapshot.get("topology_fingerprint") != self._topology_fingerprint():
            raise ValueError("snapshot topology does not match this runtime")
        for name in ("topology_version", "state_version"):
            value = snapshot.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"snapshot {name} must be a non-negative integer")

        def checked_array(name: str, dtype: np.dtype, size: int | None = None) -> np.ndarray:
            value = snapshot.get(name)
            if not isinstance(value, np.ndarray) or value.dtype != dtype or value.ndim != 1:
                raise ValueError(f"snapshot {name} must be a one-dimensional {dtype} array")
            if size is not None and value.size != size:
                raise ValueError(f"snapshot {name} must contain exactly {size} values")
            return value.copy()

        activations = checked_array("activations", np.dtype(np.float32), self.neuron_count)
        potentials = checked_array("potentials", np.dtype(np.float32), self.neuron_count)
        states = checked_array("states", np.dtype(np.uint8), self.neuron_count)
        suppressed_mask = checked_array("suppressed_mask", np.dtype(np.bool_), self.neuron_count)
        suppressed_ids = checked_array("suppressed_ids", np.dtype(np.int32))
        pending_frontier = checked_array("pending_frontier", np.dtype(np.int32))
        if not np.isfinite(activations).all() or not np.isfinite(potentials).all():
            raise ValueError("snapshot activation and potential arrays must be finite")
        if np.any(states >= len(NeuronState)):
            raise ValueError("snapshot contains an unknown neuron state")
        if (suppressed_ids.size and (np.any(suppressed_ids < 0)
                or np.any(suppressed_ids >= self.neuron_count)
                or np.any(np.diff(suppressed_ids) <= 0))):
            raise ValueError("snapshot suppressed IDs must be unique, sorted and in range")
        expected_suppressed = np.zeros(self.neuron_count, dtype=np.bool_)
        expected_suppressed[suppressed_ids] = True
        if not np.array_equal(suppressed_mask, expected_suppressed):
            raise ValueError("snapshot suppressed mask and IDs disagree")
        if not np.array_equal(states == NeuronState.SUPPRESSED, suppressed_mask):
            raise ValueError("snapshot suppressed states and mask disagree")
        if (pending_frontier.size and (np.any(pending_frontier < 0)
                or np.any(pending_frontier >= self.neuron_count)
                or np.any(np.diff(pending_frontier) <= 0)
                or np.any(states[pending_frontier] != NeuronState.ACTIVE))):
            raise ValueError("snapshot pending frontier must contain sorted active neuron IDs")
        active_ids = np.flatnonzero(states == NeuronState.ACTIVE).astype(np.int32, copy=False)
        if not np.array_equal(active_ids, pending_frontier):
            raise ValueError("snapshot active states and pending frontier disagree")
        counts = np.bincount(states, minlength=len(NeuronState)).astype(np.int64)

        self.activations_array = activations
        self.potentials_array = potentials
        self.state_array = states
        self._suppressed = suppressed_mask
        self._suppressed_ids = suppressed_ids
        self._pending_frontier = pending_frontier
        self._state_counts = counts
        self.topology_version = int(snapshot["topology_version"])
        self.state_version = int(snapshot["state_version"])

    def save_snapshot(self, path: str | os.PathLike[str]) -> None:
        """Atomically persist a versioned snapshot without Python pickle payloads."""
        target = os.path.abspath(os.fspath(path))
        parent = os.path.dirname(target)
        if not os.path.isdir(parent):
            raise FileNotFoundError(parent)
        snapshot = self.state_dict()
        metadata = {key: value for key, value in snapshot.items() if not isinstance(value, np.ndarray)}
        arrays = {key: value for key, value in snapshot.items() if isinstance(value, np.ndarray)}
        descriptor, temporary = tempfile.mkstemp(prefix=".effective-neuron-", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                np.savez_compressed(stream, metadata=np.asarray(json.dumps(metadata)), **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    def load_snapshot(self, path: str | os.PathLike[str]) -> None:
        """Load and validate a non-pickle snapshot before changing runtime state."""
        with np.load(path, allow_pickle=False) as archive:
            snapshot = json.loads(str(archive["metadata"].item()))
            for name in ("activations", "potentials", "states", "suppressed_mask",
                         "suppressed_ids", "pending_frontier"):
                snapshot[name] = archive[name].copy()
        self.load_state_dict(snapshot)

    def activations(self) -> np.ndarray:
        return self.activations_array.copy()

    def potentials(self) -> np.ndarray:
        return self.potentials_array.copy()

    def states(self) -> np.ndarray:
        return self.state_array.copy()

    @property
    def resident_bytes(self) -> int:
        arrays = (
            self.activations_array,
            self.potentials_array,
            self.bias_array,
            self.threshold_array,
            self.state_array,
            self._state_counts,
            self._suppressed,
            self._suppressed_ids,
            self._pending_frontier,
            self.edge_offsets,
            self.edge_targets,
            self.edge_weights,
        )
        return int(sum(array.nbytes for array in arrays))

    def describe(self) -> dict[str, Any]:
        state_counts = self._state_counts
        return {
            "neuron_count": self.neuron_count,
            "edge_count": int(self.edge_targets.size),
            "storage_layout": self.STORAGE_LAYOUT,
            "logical_address_space": self.LOGICAL_ADDRESS_SPACE,
            "memory_owner": self.MEMORY_OWNER,
            "physical_memory_pinning": False,
            "device_mirror_count": 0,
            "python_neuron_objects": 0,
            "resident_bytes": self.resident_bytes,
            "state_counts": {state.name: int(state_counts[state]) for state in NeuronState},
            "topology_version": self.topology_version,
            "state_version": self.state_version,
        }


__all__ = ["EffectiveNeuronRuntime", "NeuronState"]
