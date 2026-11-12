from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.foundations.compute.effective_neuron_runtime import (
    EffectiveNeuronRuntime,
    NeuronState,
)


class EffectiveNeuronRuntimeTests(unittest.TestCase):
    def test_sparse_event_path_propagates_through_memory_resident_csr_graph(self):
        runtime = EffectiveNeuronRuntime(3, [(0, 1, 0.8), (1, 2, 0.5)], activation_threshold=0.1)
        report = runtime.run({0: 1.0}, max_steps=8, scheduler="event")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["scheduler"], "event")
        self.assertEqual(report["total_edge_visits"], 2)
        self.assertEqual(report["total_activated_neurons"], 2)
        activations = runtime.activations()
        self.assertAlmostEqual(float(activations[1]), float(np.tanh(0.8)), places=6)
        self.assertAlmostEqual(float(activations[2]), float(np.tanh(np.tanh(0.8) * 0.5)), places=6)

    def test_dense_and_event_schedulers_have_identical_state_transitions_without_event_full_scans(self):
        edges = [(0, 2, 0.8), (1, 2, -0.4), (2, 3, 0.7), (2, 4, 0.2)]
        event = EffectiveNeuronRuntime(5, edges, activation_threshold=0.05)
        dense = EffectiveNeuronRuntime(5, edges, activation_threshold=0.05)
        event_report = event.run({0: 1.0, 1: 0.5}, max_steps=6, scheduler="event")
        dense_report = dense.run({0: 1.0, 1: 0.5}, max_steps=6, scheduler="dense")
        np.testing.assert_allclose(event.activations(), dense.activations(), rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(event.states(), dense.states())
        self.assertEqual(event_report["total_edge_visits"], dense_report["total_edge_visits"])
        self.assertGreater(dense_report["total_neuron_scans"], event_report["total_neuron_scans"])
        self.assertEqual(event_report["full_state_scans"], 0)
        self.assertGreater(dense_report["full_state_scans"], 0)

    def test_partial_state_is_retained_until_threshold_is_reached(self):
        runtime = EffectiveNeuronRuntime(2, [(0, 1, 0.2)], activation_threshold=0.5)
        report = runtime.run({0: 1.0}, scheduler="event")
        self.assertEqual(report["partial_neuron_count"], 1)
        self.assertEqual(int(runtime.states()[1]), int(NeuronState.PARTIAL))
        self.assertAlmostEqual(float(runtime.potentials()[1]), 0.2, places=6)

    def test_suppressed_neuron_does_not_fire_when_it_receives_input(self):
        runtime = EffectiveNeuronRuntime(2, [(0, 1, 1.0)], activation_threshold=0.1)
        runtime.suppress([1])
        runtime.run({0: 1.0}, scheduler="event")
        self.assertEqual(int(runtime.states()[1]), int(NeuronState.SUPPRESSED))
        self.assertEqual(float(runtime.activations()[1]), 0.0)

    def test_max_steps_preserves_pending_frontier_for_resume(self):
        runtime = EffectiveNeuronRuntime(3, [(0, 1, 0.8), (1, 2, 0.8), (2, 0, 0.8)], activation_threshold=0.1)
        first = runtime.run({0: 1.0}, max_steps=1, scheduler="event")
        second = runtime.run({}, max_steps=1, scheduler="event", reset_state=False)
        self.assertEqual(first["status"], "step_limit_reached")
        self.assertEqual(first["pending_neuron_count"], 1)
        self.assertEqual(second["initial_active_count"], 1)
        self.assertGreater(second["total_edge_visits"], 0)

    def test_auto_scheduler_switches_to_dense_when_frontier_is_dense(self):
        runtime = EffectiveNeuronRuntime(8, [], activation_threshold=0.1, dense_cutover=0.25)
        report = runtime.run({index: 1.0 for index in range(8)}, scheduler="auto")
        self.assertEqual(report["scheduler"], "auto")
        self.assertEqual(report["scheduler_counts"]["dense"], 1)
        self.assertEqual(report["total_neuron_scans"], 8)

    def test_connection_validation_rejects_invalid_ids_and_non_finite_weights(self):
        with self.assertRaises(ValueError):
            EffectiveNeuronRuntime(2, [(0, 2, 0.5)])
        with self.assertRaises(ValueError):
            EffectiveNeuronRuntime(2, [(0, 1, float("nan"))])

    def test_state_count_ledger_tracks_sparse_updates_and_suppression(self):
        runtime = EffectiveNeuronRuntime(4, [(0, 1, 0.2)], activation_threshold=0.5)
        runtime.suppress([3])
        report = runtime.run({0: 1.0}, scheduler="event")
        self.assertEqual(report["state_counts"]["SUPPRESSED"], 1)
        self.assertEqual(report["state_counts"]["PARTIAL"], 1)
        self.assertEqual(sum(report["state_counts"].values()), 4)
        counts = np.bincount(runtime.states(), minlength=len(NeuronState))
        self.assertEqual(report["state_counts"]["DORMANT"], int(counts[NeuronState.DORMANT]))

    def test_unsuppressing_an_active_neuron_does_not_clear_its_activity(self):
        runtime = EffectiveNeuronRuntime(2)
        runtime.run({0: 0.8}, scheduler="event")
        before = runtime.activations()
        runtime.unsuppress([0])
        np.testing.assert_array_equal(runtime.activations(), before)

    def test_reset_keeps_suppressed_neurons_but_clears_other_state(self):
        runtime = EffectiveNeuronRuntime(3, [(0, 1, 0.9)])
        runtime.suppress([2])
        runtime.run({0: 1.0}, scheduler="event", reset_state=False)
        runtime.reset_state()
        report = runtime.run({}, scheduler="event", reset_state=False)
        self.assertEqual(report["state_counts"]["SUPPRESSED"], 1)
        self.assertEqual(report["state_counts"]["DORMANT"], 2)
        self.assertEqual(sum(report["state_counts"].values()), 3)

    def test_input_and_suppression_ids_reject_non_integer_values(self):
        runtime = EffectiveNeuronRuntime(3)
        with self.assertRaises(TypeError):
            runtime.run({1.5: 1.0})
        with self.assertRaises(TypeError):
            runtime.suppress([1.5])

    def test_snapshot_round_trip_restores_pending_frontier_and_resumes(self):
        edges = [(0, 1, 0.8), (1, 2, 0.8), (2, 0, 0.8)]
        original = EffectiveNeuronRuntime(3, edges, activation_threshold=0.1)
        first = original.run({0: 1.0}, max_steps=1, scheduler="event")
        self.assertEqual(first["status"], "step_limit_reached")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.npz"
            original.save_snapshot(str(path))
            restored = EffectiveNeuronRuntime(3, edges, activation_threshold=0.1)
            restored.load_snapshot(str(path))
        np.testing.assert_array_equal(restored.activations(), original.activations())
        np.testing.assert_array_equal(restored.potentials(), original.potentials())
        np.testing.assert_array_equal(restored.states(), original.states())
        original.run({}, max_steps=1, scheduler="event", reset_state=False)
        restored.run({}, max_steps=1, scheduler="event", reset_state=False)
        np.testing.assert_allclose(restored.activations(), original.activations(), rtol=0, atol=0)

    def test_snapshot_rejects_different_topology_without_mutating_runtime(self):
        source = EffectiveNeuronRuntime(2, [(0, 1, 0.8)])
        source.run({0: 1.0}, scheduler="event")
        target = EffectiveNeuronRuntime(2, [(0, 1, 0.4)])
        before = target.activations()
        with self.assertRaisesRegex(ValueError, "topology"):
            target.load_state_dict(source.state_dict())
        np.testing.assert_array_equal(target.activations(), before)

    def test_snapshot_rejects_boolean_schema_version(self):
        runtime = EffectiveNeuronRuntime(2)
        snapshot = runtime.state_dict()
        snapshot["schema_version"] = True
        with self.assertRaisesRegex(ValueError, "schema"):
            runtime.load_state_dict(snapshot)

    def test_snapshot_rejects_active_state_missing_from_pending_frontier(self):
        runtime = EffectiveNeuronRuntime(2)
        snapshot = runtime.state_dict()
        snapshot["states"][0] = NeuronState.ACTIVE
        with self.assertRaisesRegex(ValueError, "frontier"):
            runtime.load_state_dict(snapshot)
        self.assertEqual(int(runtime.states()[0]), int(NeuronState.DORMANT))

    def test_snapshot_rejects_inconsistent_suppression_state_atomically(self):
        runtime = EffectiveNeuronRuntime(3)
        before = runtime.state_dict()
        invalid = runtime.state_dict()
        invalid["suppressed_mask"][1] = True
        with self.assertRaisesRegex(ValueError, "disagree"):
            runtime.load_state_dict(invalid)
        np.testing.assert_array_equal(runtime.states(), before["states"])

    def test_memory_footprint_is_structured_arrays_not_python_neuron_objects(self):
        runtime = EffectiveNeuronRuntime(16, [(index, index + 1, 0.5) for index in range(15)])
        report = runtime.describe()
        self.assertEqual(report["storage_layout"], "structure_of_arrays_csr")
        self.assertEqual(report["python_neuron_objects"], 0)
        self.assertGreater(report["resident_bytes"], 0)
        self.assertEqual(report["logical_address_space"], "contiguous_integer_ids")


if __name__ == "__main__":
    unittest.main()
