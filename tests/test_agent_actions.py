import tempfile
import unittest
from pathlib import Path

from src.agent_actions import SafeAgentActionGateway
from src.canonical_weights import CanonicalWeightStore
from src.capability_routing import BackendCapabilityRegistry, BackendRewardRouter
from src.foundations.runtime.feature_freeze import (
    FeatureFreezeController,
    FeatureFrozenError,
)
from src.model import TinyCharGRU
from src.state_observation import SnapshotPolicy, StateResponseService


class AgentActionGatewayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        store = CanonicalWeightStore(TinyCharGRU(vocab_size=8, embedding_dim=4, hidden_dim=6))
        self.policy = SnapshotPolicy(root / "snapshot_policy.json", default_count=24)
        self.router = BackendRewardRouter(root / "routes.json", root / "actions.jsonl")
        self.freeze_policy = FeatureFreezeController(root / "feature-freeze.json")
        self.freeze_policy.set_frozen(
            "agent.autonomous_tools", False, reason="isolated unit-test approval"
        )
        self.gateway = SafeAgentActionGateway(
            StateResponseService(store, snapshot_policy=self.policy),
            BackendCapabilityRegistry(), self.router, self.policy,
            root / "agent_actions.jsonl", freeze_policy=self.freeze_policy,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def execute(self, name, args=None):
        return self.gateway.execute(name, args or {}, justification="Inspecting a bounded runtime control", evidence=["runtime_state"])

    def test_typed_action_proposal_schema_is_strict_and_matches_allowlist(self):
        schema = self.gateway.proposal_schema()
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["properties"]["action"]["enum"]), SafeAgentActionGateway.ALLOWED)
        self.assertEqual(set(schema["required"]), SafeAgentActionGateway.PROPOSAL_FIELDS)
        self.assertEqual(len(schema["allOf"]), 4)

    def test_typed_action_proposal_contract_normalizes_and_validates(self):
        proposal = {
            "schema_version": 1,
            "proposal_id": "native-0001",
            "action": "snapshot.set_count",
            "arguments": {"count": 48},
            "justification": "Keep the snapshot budget within the approved range",
            "evidence": ["verified_runtime_profile"],
        }
        normalized = self.gateway.validate_proposal(proposal)
        self.assertEqual(normalized, proposal)
        result = self.gateway.execute_proposal(proposal)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["proposal_id"], "native-0001")
        audit = Path(self.tmp.name, "agent_actions.jsonl").read_text(encoding="utf-8")
        self.assertIn('"proposal_id": "native-0001"', audit)

    def test_typed_action_proposal_rejects_unknown_fields_and_invalid_schema(self):
        base = {
            "schema_version": 1, "proposal_id": "proposal-1", "action": "state.inspect",
            "arguments": {}, "justification": "Inspect current state", "evidence": ["user_request"],
        }
        with self.assertRaisesRegex(ValueError, "fields"):
            self.gateway.validate_proposal({**base, "execute_shell": True})
        with self.assertRaisesRegex(ValueError, "schema"):
            self.gateway.validate_proposal({**base, "schema_version": True})
        with self.assertRaisesRegex(ValueError, "proposal_id"):
            self.gateway.validate_proposal({**base, "proposal_id": "bad id"})

    def test_typed_action_proposal_checks_action_specific_arguments_before_execution(self):
        base = {
            "schema_version": 1, "proposal_id": "proposal-2", "action": "snapshot.set_count",
            "arguments": {"count": True}, "justification": "Set a bounded count", "evidence": ["profile"],
        }
        with self.assertRaisesRegex(ValueError, "count"):
            self.gateway.validate_proposal(base)
        with self.assertRaisesRegex(ValueError, "task_family"):
            self.gateway.validate_proposal({**base, "action": "route.choose", "arguments": {"task_family": "unknown"}})

    def test_agent_action_gateway_is_frozen_by_default(self):
        root = Path(self.tmp.name)
        controller = FeatureFreezeController(root / "unapproved-freeze.json")
        gateway = SafeAgentActionGateway(
            StateResponseService(snapshot_policy=self.policy),
            BackendCapabilityRegistry(), self.router, self.policy,
            root / "unapproved_actions.jsonl", freeze_policy=controller,
        )
        before = self.policy.count
        with self.assertRaises(FeatureFrozenError):
            gateway.execute(
                "snapshot.set_count", {"count": 48},
                justification="attempt while frozen", evidence=["test_case"],
            )
        self.assertEqual(self.policy.count, before)

    def test_default_backend_status_does_not_misclassify_opencl_as_npu(self):
        status = self.gateway.backend_status_provider()
        self.assertEqual(status["OpenCL_Compute"], "404_error")
        self.assertEqual(status["OpenCL_NPU"], "DEPRECATED_NOT_AN_NPU_INDICATOR")
        self.assertEqual(status["NPU_Runtime"], "NOT_INTEGRATED")

    def test_read_only_actions_return_state_and_capabilities(self):
        state = self.execute("state.inspect")
        self.assertEqual(state["status"], "ok")
        action_names = {row["action"] for row in state["state"]["available_actions"]}
        self.assertEqual(action_names, SafeAgentActionGateway.ALLOWED)
        self.assertIn("capabilities", self.execute("capabilities.inspect"))

    def test_snapshot_setting_is_bounded_and_persisted(self):
        result = self.execute("snapshot.set_count", {"count": 120})
        self.assertEqual(result["count"], 120)
        with self.assertRaises(ValueError):
            self.execute("snapshot.set_count", {"count": 10000})

    def test_snapshot_setting_rolls_back_when_audit_commit_fails(self):
        root = Path(self.tmp.name)
        audit_directory = root / "audit_is_a_directory"
        audit_directory.mkdir()
        gateway = SafeAgentActionGateway(
            StateResponseService(snapshot_policy=self.policy),
            BackendCapabilityRegistry(), self.router, self.policy, audit_directory,
        )
        before = self.policy.count
        with self.assertRaises(OSError):
            gateway.execute(
                "snapshot.set_count", {"count": 48},
                justification="Testing audit failure rollback", evidence=["test_case"],
            )
        self.assertEqual(self.policy.count, before)
        self.assertEqual(SnapshotPolicy(root / "snapshot_policy.json").count, before)

    def test_unknown_or_unbounded_operations_are_rejected_and_audited(self):
        with self.assertRaises(KeyError):
            self.execute("shell.execute", {"command": "anything"})
        with self.assertRaises(ValueError):
            self.gateway.execute("snapshot.set_count", {"count": 24}, justification="", evidence=[])
        self.assertTrue(Path(self.tmp.name, "agent_actions.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
