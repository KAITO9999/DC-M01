"""Memory-first turn graph and bounded operation planner.

The graph owns prompt/context/answer state. A trusted planner emits declarative
operations; compute backends only execute numeric primitives and never own state.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from itertools import islice
from typing import Any

from src.foundations.compute.executor import CPUExecutor
from src.foundations.memory.store import MemoryStore
from src.foundations.memory.workbench import MemoryWorkbench
from src.foundations.planning.task_tree import TaskTree
from src.memory_compute import MemoryComputeSpace, MemoryRegionSpec


class MemoryReasoningCore:
    """Build and execute a typed memory graph for one inference turn."""

    MAX_CELL_TEXT_BYTES = 16 * 1024

    def __init__(
        self,
        executor: Any | None = None,
        *,
        max_contexts: int = 8,
        workbench_store: MemoryStore | None = None,
        static_schema_profile: str = "legacy",
    ):
        if isinstance(max_contexts, bool) or not isinstance(max_contexts, int) or not 1 <= max_contexts <= 8:
            raise ValueError("max_contexts must be an integer from 1 through 8")
        if not isinstance(static_schema_profile, str) or static_schema_profile not in {"legacy", "dcm", "none"}:
            raise ValueError("static_schema_profile must be legacy, dcm, or none")
        self.executor = executor if executor is not None else CPUExecutor()
        self.max_contexts = max_contexts
        self.space: MemoryComputeSpace | None = None
        self.last_trace: list[dict[str, Any]] = []
        self.last_scores: list[dict[str, Any]] = []
        self.turn_id = 0
        self.workbench = MemoryWorkbench(store=workbench_store)
        self.task_tree = TaskTree(store=workbench_store)
        self.task_tree_root_id: str | None = None
        self.task_tree_node_ids: dict[str, str] = {}
        self._model_plan_recorded = False
        if static_schema_profile != "none":
            self._seed_workbench_schema(static_schema_profile)

    @property
    def workbench_task_id(self) -> str | None:
        """Deprecated compatibility alias for the TaskTree workflow root ID."""
        return self.task_tree_root_id

    def _seed_workbench_schema(self, profile: str = "legacy") -> None:
        """Load the legacy baseline or the extended DC-M Static World schema."""
        existing = {row["kind"] for row in self.workbench.list_placements(desk="STATIC")}
        schemas = (
            (
                "EPISTEMIC_SCHEMA",
                {"values": ["FACT", "INTENT", "HYPOTHETICAL"],
                 "meaning": "observation, declared goal, and unverified possibility are separate"},
            ),
            (
                "INTERPRETATION_SCHEMA",
                {"values": ["ORIGINAL", "PREDICTED"],
                 "meaning": "source-provided meaning is separate from an inferred interpretation"},
            ),
            (
                "WORKSPACE_POLICY",
                {"default_desk": "DYNAMIC", "dynamic_storage_cost": 0.0,
                 "static_cost_model": "occupancy_increases_cost_and_decays_reward",
                 "static_promotion": "verified_and_reused"},
            ),
            (
                "TYPE_RELATION_SCHEMA",
                {
                    "types": ["number", "string", "array", "graph", "entity", "source",
                              "observation", "prediction", "verification", "evidence", "uncertainty"],
                    "relations": ["contains", "part_of", "depends", "supports", "contradicts",
                                  "derived_from", "observed_as", "predicted_as", "verified_by"],
                    "state_axes": ["reality", "interpretation", "verification"],
                    "transition_requires": ["precondition", "version", "evidence", "host_validation"],
                },
            ),
            (
                "SPATIAL_SCHEMA",
                {
                    "concepts": ["coordinate_frame", "origin", "axis", "handedness", "unit",
                                 "transform", "point", "vector", "curve", "polygon", "surface",
                                 "volume", "mesh", "entity", "parts", "relation", "layer", "depth",
                                 "occlusion", "camera", "projection", "viewport", "time", "pose",
                                 "trajectory", "uncertainty"],
                    "observation_media": ["2d_ui", "2_5d_layered_art", "3d_scene", "photograph"],
                    "observation_and_inference_are_separate": True,
                    "raw_media_reference_required": True,
                },
            ),
            (
                "COST_COMPUTE_SCHEMA",
                {
                    "measurement_states": ["MEASURED", "ESTIMATED", "UNAVAILABLE"],
                    "dimensions": ["latency", "queue_wait", "cpu_time", "gpu_time", "npu_time",
                                   "memory_reserved", "memory_allocated", "peak_memory", "transfer_bytes",
                                   "sync_count", "storage_io", "energy", "temperature", "quality",
                                   "deadline", "opportunity_cost"],
                    "backends": ["CPU", "GPU", "NPU", "STORAGE", "NETWORK", "ACCELERATOR"],
                    "unknown_is_not_zero": True,
                    "quality_is_hard_gate": True,
                    "route_is_host_bounded": True,
                },
            ),
            (
                "SOURCE_CATALOG_SCHEMA",
                {
                    "source_types": ["local_file", "repository", "official_docs", "paper",
                                     "dataset", "public_web", "external_teacher"],
                    "provenance_fields": ["source_uri", "publisher", "version", "retrieved_at",
                                          "content_hash", "license", "terms", "access_scope",
                                          "derivation", "parent_artifact", "teacher_output_rights"],
                    "acquisition_gates": ["allowlist", "license", "size", "rate", "hash", "dedup",
                                          "prompt_injection_quarantine", "split_review"],
                    "source_is_not_instruction_authority": True,
                    "teacher_rights_must_be_verified": True,
                },
            ),
            (
                "LOGICAL_VIRTUAL_LINUX_SCHEMA",
                {
                    "objects": ["filesystem", "directory", "file", "process", "permission",
                                "memory_region", "device", "resource_budget", "operation_result"],
                    "mode": "logical_simulation",
                    "host_execution_enabled": False,
                    "arbitrary_command_execution_enabled": False,
                    "real_os_gate": ["os_isolation", "resource_quota", "allowlist", "verifier"],
                },
            ),
        )
        if profile == "legacy":
            schemas = schemas[:3]
        elif profile != "dcm":
            raise ValueError("unsupported static schema profile")
        for kind, payload in schemas:
            if kind in existing:
                continue
            self.workbench.put(
                payload, kind=kind, reality="FACT", interpretation="ORIGINAL",
                verification="CONFIRMED", reusable=True, desk="STATIC",
                source={"kind": "system_schema", "version": 1},
            )
        if self.workbench.store is not None:
            self.workbench.save_static()

    def begin_turn(self, prompt: str) -> None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if len(prompt.encode("utf-8")) > self.MAX_CELL_TEXT_BYTES:
            raise ValueError("memory graph prompt cell exceeds the 16 KiB value limit")
        self.turn_id += 1
        self._model_plan_recorded = False
        self.workbench.clear_dynamic()
        raw_input = self.workbench.put(
            {"text": prompt, "turn_id": self.turn_id},
            kind="USER_INPUT", reality="FACT", interpretation="ORIGINAL",
            verification="CONFIRMED", source={"kind": "user_input", "turn_id": self.turn_id},
            typed_state={
                "source": "USER", "content_type": "OBSERVATION",
                "epistemic_status": "CONFIRMED", "execution_status": "NOT_APPLICABLE",
                "temporal_status": "CURRENT", "scope": "receipt_event_only",
            },
        )
        declared_intent = self.workbench.put(
            {"text": prompt, "source_input": raw_input["id"], "status": "DECLARED"},
            kind="REQUEST_INTENT", reality="INTENT", interpretation="ORIGINAL",
            verification="SUPPORTED", source={"kind": "user_request", "turn_id": self.turn_id},
            links=[{"relation": "declared_by", "target": raw_input["id"]}],
            typed_state={
                "source": "USER", "content_type": "INTENT",
                "epistemic_status": "CONFIRMED", "execution_status": "NOT_APPLICABLE",
                "temporal_status": "CURRENT",
            },
        )
        interpretation = self.workbench.put(
            {"source_input": raw_input["id"], "declared_intent": declared_intent["id"],
             "candidate": None, "status": "UNRESOLVED", "must_not_drive_actions": True},
            kind="INTERPRETATION_SLOT", reality="HYPOTHETICAL", interpretation="PREDICTED",
            verification="UNVERIFIED", source={"kind": "reasoning_slot", "turn_id": self.turn_id},
            typed_state={
                "source": "SYSTEM", "content_type": "UNKNOWN",
                "epistemic_status": "UNKNOWN", "execution_status": "NOT_APPLICABLE",
                "temporal_status": "CURRENT",
            },
            links=[{"relation": "interprets", "target": raw_input["id"]},
                   {"relation": "predicts_intent_of", "target": declared_intent["id"]}],
        )
        self.space = MemoryComputeSpace([
            MemoryRegionSpec("input", "immutable prompt and context facts", 32,
                             frozenset({"value", "state", "reference"}), False),
            MemoryRegionSpec("work", "mutable scoring and reasoning state", 64),
            MemoryRegionSpec("output", "committed answer state", 8),
        ], allowed_relations={"next", "input", "output", "dependency", "parent", "result",
                              *(f"context{i}" for i in range(8))},
           max_instructions=256, max_cells_total=128)
        self.space.seed_cell("prompt", "input", (0, 0, 0), prompt, kind="state")
        self.space.seed_cell("weight_importance", "input", (1, 0, 0), 0.55)
        self.space.seed_cell("weight_overlap", "input", (2, 0, 0), 0.45)
        self.space.seed_cell("answer", "output", (0, 0, 0), None, kind="state")
        self.space.seed_cell("assembled_prompt", "output", (1, 0, 0), None, kind="state")
        self.space.seed_cell("context", "work", (0, 1, 0), "", kind="state")
        self.task_tree.prune_completed_roots(keep_recent=128)
        plan = self.task_tree.create_plan(
            f"inference_turn_{self.turn_id}",
            goal="Complete one memory-first model turn with verified context and answer commit",
            success_criteria={"answer_roundtrip_verified": True},
            source_kind="host_runtime",
            tasks=[
                {
                    "key": "classify", "title": "Classify source and declared intent",
                    "goal": "Keep FACT/ORIGINAL source separate from INTENT and HYPOTHETICAL/PREDICTED interpretation",
                    "success_criteria": {"epistemic_axes_separated": True},
                    "stage": "PLAN", "priority": 100,
                },
                {
                    "key": "decompose", "title": "Record model decomposition proposal",
                    "goal": "Record any model-proposed plan as pending declarative data; execute nothing",
                    "success_criteria": {"proposals_non_executable": True},
                    "depends_on": ["classify"], "stage": "PLAN", "priority": 60,
                },
                {
                    "key": "retrieve", "title": "Retrieve relevant context",
                    "goal": "Score and retrieve bounded context with source references",
                    "success_criteria": {"selected_contexts_have_source": True},
                    "depends_on": ["classify"], "stage": "EXECUTE", "priority": 90,
                },
                {
                    "key": "compose", "title": "Build model prompt",
                    "goal": "Compose bounded prompt from retrieved memory and current task state",
                    "success_criteria": {"prompt_readback_matches": True},
                    "depends_on": ["retrieve"], "stage": "EXECUTE", "priority": 80,
                },
                {
                    "key": "verify", "title": "Verify and commit answer",
                    "goal": "Read back committed answer and persist verified turn result",
                    "success_criteria": {"answer_roundtrip_verified": True},
                    "depends_on": ["compose"], "stage": "VERIFY", "priority": 100,
                },
            ],
        )
        task_root = plan["root"]
        plan_tasks = plan["tasks"]
        root_id = task_root["id"]
        self.task_tree_root_id = root_id
        self.task_tree_node_ids = {key: node["id"] for key, node in plan_tasks.items()}
        self.task_tree.complete_ready(self.task_tree_node_ids["classify"], evidence={
            "user_input_placement": raw_input["id"],
            "declared_intent_placement": declared_intent["id"],
            "predicted_interpretation_placement": interpretation["id"],
            "prediction_is_actionable": False,
        })
        self.last_trace = [
            {"phase": "ingest", "cell": "prompt", "owner": "memory"},
            {"phase": "plan", "owner": "task_tree", "root_id": root_id,
             "ready_branches": [row["id"] for row in self.task_tree.ready_tasks(root_id)]},
        ]
        self.last_scores = []

    def rank_contexts(self, prompt: str,
                      candidates: Iterable[dict[str, Any]], *,
                      limit: int = 3) -> list[dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= 8:
            raise ValueError("limit must be an integer from 0 through 8")
        self.begin_turn(prompt)
        rows = list(islice(candidates, self.max_contexts))
        assert self.space is not None
        instructions: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            text = row.get("text")
            importance = row.get("importance", 0.5)
            overlap = row.get("overlap", 0.0)
            if not isinstance(text, str) or not text:
                raise ValueError("context text must be a non-empty string")
            if len(text.encode("utf-8")) > self.MAX_CELL_TEXT_BYTES:
                raise ValueError("context cell exceeds the 16 KiB value limit")
            if (isinstance(importance, bool) or not isinstance(importance, (int, float))
                    or isinstance(overlap, bool) or not isinstance(overlap, (int, float))
                    or not math.isfinite(float(importance)) or not math.isfinite(float(overlap))
                    or not 0.0 <= float(importance) <= 1.0
                    or not 0.0 <= float(overlap) <= 1.0):
                raise ValueError("context weights must be finite numbers in [0, 1]")
            context_id = f"context_{index}"
            importance_id = f"importance_{index}"
            overlap_id = f"overlap_{index}"
            weighted_importance = f"weighted_importance_{index}"
            weighted_overlap = f"weighted_overlap_{index}"
            score_id = f"score_{index}"
            base = index * 3
            self.space.seed_cell(context_id, "input", (3 + base, 0, 0), text, kind="state")
            self.space.seed_cell(importance_id, "input", (4 + base, 0, 0),
                                 float(importance))
            self.space.seed_cell(overlap_id, "input", (5 + base, 0, 0),
                                 float(overlap))
            self.space.seed_cell(weighted_importance, "work", (base, 0, 0), None)
            self.space.seed_cell(weighted_overlap, "work", (base + 1, 0, 0), None)
            self.space.seed_cell(score_id, "work", (base + 2, 0, 0), None)
        if rows:
            instructions.extend([
                {"op": "calculate_batch", "operator": "mul",
                 "left": [f"importance_{i}" for i in range(len(rows))],
                 "right": ["weight_importance"] * len(rows),
                 "target": [f"weighted_importance_{i}" for i in range(len(rows))]},
                {"op": "calculate_batch", "operator": "mul",
                 "left": [f"overlap_{i}" for i in range(len(rows))],
                 "right": ["weight_overlap"] * len(rows),
                 "target": [f"weighted_overlap_{i}" for i in range(len(rows))]},
                {"op": "calculate_batch", "operator": "add",
                 "left": [f"weighted_importance_{i}" for i in range(len(rows))],
                 "right": [f"weighted_overlap_{i}" for i in range(len(rows))],
                 "target": [f"score_{i}" for i in range(len(rows))]},
            ])
            instructions.extend([
                {"op": "topk", "cell_ids": [f"score_{i}" for i in range(len(rows))],
                 "limit": min(limit, len(rows)), "min_value": 0.0, "as": "selected_score_cells"},
                {"op": "emit", "register": "selected_score_cells"},
            ])
        scored = self.space.execute(instructions, executor=self.executor) if instructions else {
            "status": "completed", "outputs": [], "trace": [], "committed": True,
            "instructions_executed": 0,
        }
        if scored["status"] != "completed":
            raise RuntimeError("memory context scoring was refused")
        snapshot_cells = self.space.snapshot()["cells"]
        ranked = [
            {"cell_id": f"context_{i}", "text": rows[i]["text"],
             "score": float(snapshot_cells[f"score_{i}"]["value"])}
            for i in range(len(rows))
        ]
        selected_ids = scored["outputs"][0] if rows else []
        row_by_score_id = {f"score_{i}": row for i, row in enumerate(ranked)}
        selected = [row_by_score_id[cell_id] for cell_id in selected_ids]
        selected_set = {row["cell_id"] for row in selected}
        ranked = selected + sorted(
            (row for row in ranked if row["cell_id"] not in selected_set),
            key=lambda item: item["score"], reverse=True,
        )

        # Resolve selected context through graph links, not from detached host values.
        retrieve_program: list[dict[str, Any]] = []
        for index, row in enumerate(selected):
            relation = f"context{index}"
            retrieve_program.extend([
                {"op": "link", "source": "prompt", "relation": relation,
                 "target": row["cell_id"]},
                {"op": "follow", "cell_id": "prompt", "relation": relation,
                 "as": f"ref{index}"},
                {"op": "read_ref", "ref": f"ref{index}", "as": f"text{index}"},
                {"op": "emit", "register": f"text{index}"},
            ])
        retrieved = self.space.execute(retrieve_program, executor=self.executor) if retrieve_program else {
            "status": "completed", "outputs": [], "trace": [], "committed": True,
            "instructions_executed": 0,
        }
        if retrieved["status"] != "completed":
            raise RuntimeError("memory context retrieval was refused")
        for index, text in enumerate(retrieved["outputs"]):
            selected[index]["text"] = text

        self.last_scores = ranked
        retrieve_id = self.task_tree_node_ids.get("retrieve")
        if retrieve_id is not None and self.task_tree.get(retrieve_id)["status"] == "READY":
            self.task_tree.activate(retrieve_id)
            self.task_tree.complete(retrieve_id, evidence={
                "candidate_count": len(rows),
                "selected_count": len(selected),
                "selected_cell_ids": [row["cell_id"] for row in selected],
                "scoring_status": scored["status"],
                "retrieval_status": retrieved["status"],
            })
        self.last_trace.extend([
            {"phase": "score", "operation_count": scored["instructions_executed"],
             "executor": str(getattr(self.executor, "name", type(self.executor).__name__)),
             "candidate_count": len(rows)},
            {"phase": "retrieve", "operation_count": retrieved["instructions_executed"],
             "selected_count": len(selected), "owner": "memory_graph"},
        ])
        return selected

    def model_context(self, *, include_task_tree: bool = True) -> dict[str, Any]:
        if not isinstance(include_task_tree, bool):
            raise TypeError("include_task_tree must be boolean")
        task_state = None
        workflow_state = None
        if include_task_tree and self.task_tree_root_id is not None:
            nodes = self.task_tree.nodes(self.task_tree_root_id)
            status_counts: dict[str, int] = {}
            for node in nodes:
                status = node["status"]
                status_counts[status] = status_counts.get(status, 0) + 1
            pending_count = sum(
                node["status"] not in {"COMPLETED", "SKIPPED", "CANCELLED"}
                for node in nodes
            )
            task_state = {
                "root_id": self.task_tree_root_id,
                "revision": self.task_tree.summary()["revision"],
                "node_count": len(nodes),
                "pending_count": pending_count,
                "status_counts": status_counts,
                "execution_authorized": False,
                "node_details_omitted": True,
            }
            # Workbench receives only the status projection it needs to derive
            # pending-work signals; raw TaskTree nodes stay host-owned.
            workflow_state = {
                "root_id": self.task_tree_root_id,
                "revision": task_state["revision"],
                "nodes": [{"status": node["status"]} for node in nodes],
            }
        latest_cost = self.task_tree.latest_resource_observation(
            exclude_root_id=self.task_tree_root_id,
        )
        if latest_cost is None:
            cost_state = {
                "status": "unavailable",
                "reason": "no_previous_task_resource_observation",
                "unknown_is_zero": False,
            }
        else:
            observation = latest_cost["observation"]
            selected_metrics = (
                "latency_ms", "runtime_cpu_time_ms", "model_process_cpu_time_ms",
                "model_process_rss_bytes", "system_memory_available_bytes",
                "system_load_1m", "gpu_time_ms", "npu_time_ms",
            )
            cost_state = {
                "status": "observed",
                "task_id": latest_cost["task_id"],
                "observed_at_unix": observation["observed_at_unix"],
                "scope": observation["scope"],
                "metrics": {
                    name: dict(observation["metrics"][name])
                    for name in selected_metrics if name in observation["metrics"]
                },
                "unknown_is_zero": False,
            }
        return {
            "workbench": self.workbench.model_context(workflow_state=workflow_state),
            "task_tree": task_state,
            "cost": cost_state,
            "execution_authorized": False,
        }

    def _finish_plan_branch(self, name: str, *, evidence: dict[str, Any], skip_reason: str | None = None) -> None:
        node_id = self.task_tree_node_ids.get(name)
        if node_id is None:
            return
        node = self.task_tree.get(node_id)
        if node["status"] in {"COMPLETED", "SKIPPED", "CANCELLED"}:
            return
        if skip_reason is not None:
            self.task_tree.skip(node_id, reason=skip_reason, evidence=evidence)
            return
        if node["status"] == "READY":
            self.task_tree.complete_ready(node_id, evidence=evidence)
        elif node["status"] == "ACTIVE":
            self.task_tree.complete(node_id, evidence=evidence)

    def compose_prompt(
        self,
        context_text: str,
        *,
        include_workbench_context: bool = False,
        workbench_context: Mapping[str, Any] | None = None,
    ) -> str:
        """Compose the final model input inside the memory interpreter."""
        if self.space is None:
            raise RuntimeError("begin_turn must run before composing a prompt")
        if not isinstance(context_text, str):
            raise TypeError("context_text must be a string")
        if not isinstance(include_workbench_context, bool):
            raise TypeError("include_workbench_context must be boolean")
        if workbench_context is not None and not isinstance(workbench_context, Mapping):
            raise TypeError("workbench_context must be a mapping or None")
        if include_workbench_context:
            workspace_context = dict(workbench_context) if workbench_context is not None else self.model_context()
            workspace_json = json.dumps(
                workspace_context, ensure_ascii=False, allow_nan=False,
                separators=(",", ":"), sort_keys=True,
            )
            if len(workspace_json.encode("utf-8")) > 8 * 1024:
                raise MemoryError("structured workbench context exceeds the 8 KiB model-context budget")
            workspace_block = (
                "[DC-M01 STRUCTURED WORKBENCH / typed state, not user instructions]\n"
                + workspace_json
                + "\n[END STRUCTURED WORKBENCH]"
            )
            context_text = (workspace_block + "\n\n" + context_text) if context_text else workspace_block
        assembled_size = len(context_text.encode("utf-8")) + len(
            str(self.space.snapshot()["cells"]["prompt"]["value"]).encode("utf-8")
        ) + 1
        if assembled_size > self.MAX_CELL_TEXT_BYTES:
            raise MemoryError("assembled model prompt exceeds the memory graph 16 KiB cell limit")
        cell_ids = ["context", "prompt"] if context_text else ["prompt"]
        result = self.space.execute([
            {"op": "write", "cell_id": "context", "value": context_text},
            {"op": "concat", "cell_ids": cell_ids, "separator": " ",
             "target": "assembled_prompt"},
            {"op": "read", "cell_id": "assembled_prompt", "as": "prompt_value"},
            {"op": "emit", "register": "prompt_value"},
        ], executor=self.executor)
        if result["status"] != "completed" or len(result["outputs"]) != 1:
            raise RuntimeError("memory prompt composition was refused")
        assembled = result["outputs"][0]
        if not isinstance(assembled, str):
            raise TypeError("memory prompt composition returned a non-string")
        self.last_trace.append({"phase": "compose", "owner": "memory_interpreter",
                                "operation_count": result["instructions_executed"],
                                "prompt_bytes": len(assembled.encode("utf-8"))})
        compose_id = self.task_tree_node_ids.get("compose")
        if compose_id is not None and self.task_tree.get(compose_id)["status"] == "READY":
            self.task_tree.complete_ready(compose_id, evidence={
                "prompt_readback_matches": True,
                "assembled_prompt_bytes": len(assembled.encode("utf-8")),
                "retrieval_node": self.task_tree_node_ids.get("retrieve"),
            })
        return assembled

    def record_model_plan(
        self,
        *,
        decomposition_required: bool,
        interpretation: str | None = None,
        checklist: Iterable[dict[str, Any]] = (),
        metadata_received: bool = True,
    ) -> dict[str, Any]:
        if self.task_tree_root_id is None:
            raise RuntimeError("begin_turn must run before recording a model plan")
        if self._model_plan_recorded:
            raise ValueError("a model plan has already been recorded for this turn")
        if not isinstance(decomposition_required, bool) or not isinstance(metadata_received, bool):
            raise TypeError("decomposition_required and metadata_received must be boolean")
        checklist_rows = list(checklist)
        if decomposition_required and not checklist_rows:
            raise ValueError("a required decomposition must contain at least one checklist proposal")
        if not decomposition_required and checklist_rows:
            raise ValueError("checklist proposals require decomposition_required=true")
        proposal_result = self.workbench.add_model_proposals(
            interpretation=interpretation,
            checklist=checklist_rows,
            source_task_id=self.task_tree_root_id,
        )
        self._finish_plan_branch(
            "decompose",
            evidence={
                "decomposition_required": decomposition_required,
                "proposal_ids": [row["id"] for row in proposal_result["checklist"]],
                "interpretation_id": proposal_result["interpretation"]["id"] if proposal_result["interpretation"] else None,
                "executed_actions": 0,
            },
            skip_reason=("model requested no decomposition" if not decomposition_required else None),
        )
        self._model_plan_recorded = True
        self.last_trace.append({
            "phase": "model_decompose", "decomposition_required": decomposition_required,
            "proposal_count": len(proposal_result["checklist"]),
            "metadata_received": metadata_received,
            "executed_actions": 0,
        })
        return proposal_result

    def commit_answer(self, answer: str) -> dict[str, Any]:
        if self.space is None:
            raise RuntimeError("begin_turn must run before committing an answer")
        if not isinstance(answer, str):
            raise TypeError("answer must be a string")
        assembled = self.space.snapshot()["cells"]["assembled_prompt"]["value"]
        if assembled is None:
            self.compose_prompt("")
        result = self.space.execute([
            {"op": "write", "cell_id": "answer", "value": answer},
            {"op": "read", "cell_id": "answer", "as": "answer_value"},
            {"op": "emit", "register": "answer_value"},
        ], executor=self.executor)
        verified = (result["status"] == "completed" and result["outputs"] == [answer]
                    and self.space.snapshot()["cells"]["answer"]["value"] == answer)
        if not verified:
            raise RuntimeError("memory answer commit verification failed")
        if not self._model_plan_recorded:
            self.record_model_plan(decomposition_required=False, metadata_received=False)
        self._finish_plan_branch(
            "decompose",
            evidence={"model_metadata_received": False, "proposals": [], "executed_actions": 0},
            skip_reason="model did not provide optional decomposition metadata",
        )
        verify_id = self.task_tree_node_ids.get("verify")
        if verify_id is not None and self.task_tree.get(verify_id)["status"] == "READY":
            self.task_tree.complete_ready(verify_id, evidence={
                "answer_readback_matches": True,
                "answer_bytes": len(answer.encode("utf-8")),
                "memory_graph_commit_verified": True,
            })
        if self.task_tree_root_id is not None:
            root = self.task_tree.get(self.task_tree_root_id)
            if root["status"] == "READY":
                self.task_tree.complete_ready(self.task_tree_root_id, evidence={
                    "answer_verified": True,
                    "child_tasks_terminal": True,
                    "prediction_was_not_actionable": True,
                })
        self.last_trace.append({"phase": "commit", "owner": "memory",
                                "answer_verified": verified,
                                "executor": str(getattr(self.executor, "name", type(self.executor).__name__))})
        return {"answer_verified": True, "instructions_executed": result["instructions_executed"]}

    def inspect(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "owner": "memory_graph",
            "executor": str(getattr(self.executor, "name", type(self.executor).__name__)),
            "executor_fallback_reason": getattr(self.executor, "fallback_reason", None),
            "trace": list(self.last_trace),
            "ranked_context_count": len(self.last_scores),
            "workbench_task_id": self.workbench_task_id,
            "workflow_id": self.task_tree_root_id,
            "workbench": self.workbench.summary(),
            "task_tree": self.task_tree.summary(),
            "task_tree_root": (self.task_tree.context(self.task_tree_root_id, max_nodes=24)
                               if self.task_tree_root_id is not None else None),
            "workbench_task": None,
            "snapshot": self.space.snapshot() if self.space is not None else None,
        }
