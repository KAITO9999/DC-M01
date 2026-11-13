from __future__ import annotations

import unittest

import torch

from src.ai.native.effective_neuron_bridge import NativeMemoryStateBridge
from src.ai.native.model import TinyCharGRU
from src.foundations.compute.effective_neuron_runtime import (
    EffectiveNeuronRuntime,
    NeuronState,
)


class NativeMemoryStateBridgeTests(unittest.TestCase):
    def setUp(self):
        self.model = TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=5)
        self.runtime = EffectiveNeuronRuntime(5, [(0, 1, 0.8), (1, 2, 0.5)])
        self.bridge = NativeMemoryStateBridge(self.model, self.runtime)

    def test_gru_hidden_state_and_effective_neuron_state_remain_distinct(self):
        logits, hidden = self.bridge.forward_step(torch.tensor([[1]], dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (1, 8))
        self.assertEqual(tuple(hidden.shape), (1, 1, 5))
        self.assertTrue(torch.equal(self.bridge.gru_hidden_state, hidden))
        self.assertEqual(self.runtime.state_version, 0)
        self.assertEqual(self.bridge.describe()['state_ownership']['gru_hidden'], 'torch_tensor')
        self.assertEqual(self.bridge.describe()['state_ownership']['effective_neuron'], 'cpu_soa_csr')

    def test_normal_cached_generation_reports_recurrent_state_to_bridge(self):
        from src.ai.native.model import CharTokenizer

        tokenizer = CharTokenizer.from_texts(["prompt", "answer"])
        model = TinyCharGRU(tokenizer.vocab_size, embedding_dim=4, hidden_dim=5)
        bridge = NativeMemoryStateBridge(model, EffectiveNeuronRuntime(5))
        expected = model.generate_cached("prompt", tokenizer, max_new_tokens=5)
        actual = model.generate_cached(
            "prompt", tokenizer, max_new_tokens=5,
            state_observer=bridge.observe_gru_hidden,
        )
        self.assertEqual(actual, expected)
        self.assertIsNotNone(bridge.gru_hidden_state)
        self.assertEqual(tuple(bridge.gru_hidden_state.shape), (1, 1, 5))

    def test_gru_bridge_preserves_batched_hidden_state(self):
        _, hidden = self.bridge.forward_step(torch.tensor([[1], [2]], dtype=torch.long))
        snapshot = self.bridge.state_dict()
        self.bridge.load_state_dict(snapshot)
        self.assertEqual(tuple(self.bridge.gru_hidden_state.shape), (1, 2, 5))
        self.assertTrue(torch.equal(self.bridge.gru_hidden_state, hidden))

    def test_model_proposal_is_pending_until_host_approval(self):
        proposal = self.bridge.propose_memory_operation('activate', neuron_ids=[0], values=[1.0])
        self.assertEqual(self.runtime.state_version, 0)
        self.assertEqual(proposal['status'], 'pending')
        approval = self.bridge.approve_proposal(proposal, max_neurons=1)
        result = self.bridge.execute_approved(proposal, approval)
        self.assertEqual(result['status'], 'applied')
        self.assertGreater(self.runtime.state_version, 0)
        self.assertGreater(float(self.runtime.activations()[1]), 0.0)
        self.assertEqual(int(self.runtime.states()[0]), int(NeuronState.DORMANT))

    def test_unapproved_or_modified_proposal_cannot_mutate_memory(self):
        proposal = self.bridge.propose_memory_operation('suppress', neuron_ids=[2])
        approval = self.bridge.approve_proposal(proposal, max_neurons=1)
        modified = dict(proposal, neuron_ids=[1])
        with self.assertRaisesRegex(ValueError, 'approval'):
            self.bridge.execute_approved(modified, approval)
        self.assertEqual(self.runtime.state_version, 0)

    def test_stale_proposal_is_rejected_after_memory_changes(self):
        proposal = self.bridge.propose_memory_operation('suppress', neuron_ids=[2])
        approval = self.bridge.approve_proposal(proposal, max_neurons=1)
        self.runtime.suppress([4])
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.bridge.execute_approved(proposal, approval)

    def test_read_proposal_needs_no_mutation_approval_and_returns_typed_state(self):
        proposal = self.bridge.propose_memory_operation('read', neuron_ids=[0, 1])
        result = self.bridge.execute_read(proposal)
        self.assertEqual(result['operation'], 'read')
        self.assertEqual(result['neurons'][0]['neuron_id'], 0)
        self.assertEqual(self.runtime.state_version, 0)

    def test_connect_and_reweight_are_host_approved_topology_mutations(self):
        connect = self.bridge.propose_memory_operation('connect', source=2, target=3, weight=0.4)
        approval = self.bridge.approve_proposal(connect, max_neurons=2)
        self.bridge.execute_approved(connect, approval)
        self.assertEqual(self.runtime.topology_version, 1)
        reweight = self.bridge.propose_memory_operation('reweight', source=2, target=3, weight=0.9)
        approval = self.bridge.approve_proposal(reweight, max_neurons=2)
        self.bridge.execute_approved(reweight, approval)
        self.assertEqual(self.runtime.topology_version, 2)
        self.assertAlmostEqual(self.bridge.connection_rows()[-1][2], 0.9, places=6)

    def test_snapshot_round_trip_restores_both_state_domains(self):
        _, hidden = self.bridge.forward_step(torch.tensor([[1]], dtype=torch.long))
        proposal = self.bridge.propose_memory_operation('activate', neuron_ids=[0], values=[1.0])
        approval = self.bridge.approve_proposal(proposal, max_neurons=1)
        self.bridge.execute_approved(proposal, approval)
        snapshot = self.bridge.state_dict()
        restored_runtime = EffectiveNeuronRuntime(5, self.bridge.connection_rows())
        restored = NativeMemoryStateBridge(self.model, restored_runtime)
        restored.load_state_dict(snapshot)
        self.assertTrue(torch.equal(restored.gru_hidden_state, hidden))
        torch.testing.assert_close(restored_runtime.activations(), self.runtime.activations())
        self.assertEqual(restored_runtime.state_version, self.runtime.state_version)

    def test_bridge_snapshot_persists_without_pickle_and_restores_both_state_domains(self):
        import tempfile
        from pathlib import Path

        _, hidden = self.bridge.forward_step(torch.tensor([[1]], dtype=torch.long))
        proposal = self.bridge.propose_memory_operation('activate', neuron_ids=[0], values=[1.0])
        approval = self.bridge.approve_proposal(proposal, max_neurons=1)
        self.bridge.execute_approved(proposal, approval)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bridge.npz'
            self.bridge.save_snapshot(path)
            restored_runtime = EffectiveNeuronRuntime(5, self.bridge.connection_rows())
            restored = NativeMemoryStateBridge(self.model, restored_runtime)
            restored.load_snapshot(path)
        self.assertTrue(torch.equal(restored.gru_hidden_state, hidden))
        torch.testing.assert_close(restored_runtime.activations(), self.runtime.activations())
        self.assertEqual(restored_runtime.state_version, self.runtime.state_version)

    def test_bridge_snapshot_rejects_corrupt_archive_without_mutating_live_state(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bridge.npz'
            self.bridge.save_snapshot(path)
            path.write_bytes(b'not an npz archive')
            before = self.runtime.state_dict()
            with self.assertRaises(ValueError):
                self.bridge.load_snapshot(path)
            after = self.runtime.state_dict()
        self.assertEqual(before['state_version'], after['state_version'])
        self.assertTrue((before['activations'] == after['activations']).all())

    def test_snapshot_rejects_model_shape_mismatch_without_mutating_runtime(self):
        snapshot = self.bridge.state_dict()
        incompatible_model = TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6)
        incompatible_runtime = EffectiveNeuronRuntime(6)
        incompatible = NativeMemoryStateBridge(incompatible_model, incompatible_runtime)
        with self.assertRaisesRegex(ValueError, 'model architecture'):
            incompatible.load_state_dict(snapshot)
        self.assertEqual(incompatible_runtime.state_version, 0)

    def test_invalid_operation_and_unbounded_budget_are_rejected(self):
        with self.assertRaises(ValueError):
            self.bridge.propose_memory_operation('delete_all', neuron_ids=[0])
        proposal = self.bridge.propose_memory_operation('suppress', neuron_ids=[0, 1])
        with self.assertRaises(ValueError):
            self.bridge.approve_proposal(proposal, max_neurons=1)


if __name__ == '__main__':
    unittest.main()
