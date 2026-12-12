"""Persistent hierarchical task planning with independent DAG dependencies.

The planner stores intent and evidence only. It never executes node actions or
grants tool permissions; side effects remain behind the host execution gateway.
"""
from __future__ import annotations

import copy
import json
import math
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from src.foundations.memory.store import MemoryStore

TERMINAL_STATES = frozenset({"COMPLETED", "SKIPPED", "CANCELLED"})
TASK_STATES = frozenset({"PLANNED", "WAITING", "READY", "ACTIVE", "BLOCKED", "COMPLETED", "SKIPPED", "CANCELLED"})
STAGES = frozenset({"PLAN", "EXECUTE", "VERIFY", "COMMIT"})


class TaskTreeError(ValueError):
    """A task graph, transition, or persistent record is invalid."""


def _json_copy(value: Any, field: str) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must contain finite JSON-compatible data") from exc


def _nonnegative_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return number


class TaskTree:
    """Persistent parent/child hierarchy plus independent DAG prerequisites.

    Approval is approval of a plan only. It never authorizes a tool or side effect.
    """

    SNAPSHOT_NAME = "task_tree_v1"
    SCHEMA_VERSION = 1
    MAX_NODES = 8192
    MAX_EVENTS = 256
    MAX_CHILDREN = 512

    def __init__(self, *, store: MemoryStore | None = None, max_nodes: int = MAX_NODES) -> None:
        if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or not 1 <= max_nodes <= self.MAX_NODES:
            raise ValueError(f"max_nodes must be an integer in [1, {self.MAX_NODES}]")
        self.store = store
        self.max_nodes = max_nodes
        self._lock = threading.RLock()
        self._next_id = 1
        self._revision = 0
        self._nodes: dict[str, dict[str, Any]] = {}
        self._events: list[dict[str, Any]] = []
        if store is not None:
            try:
                snapshot = store.load_snapshot(self.SNAPSHOT_NAME)
            except FileNotFoundError:
                snapshot = None
            if snapshot is not None:
                self._load_snapshot(snapshot)

    def _validate_node(self, node_id: str, node: Any) -> None:
        if not isinstance(node_id, str) or not isinstance(node, dict) or node.get("id") != node_id:
            raise TaskTreeError("invalid task-tree node identity")
        if node.get("status") not in TASK_STATES or node.get("stage") not in STAGES:
            raise TaskTreeError(f"invalid state/stage for task node {node_id}")
        if node.get("reality") not in {"INTENT", "HYPOTHETICAL"} or node.get("interpretation") not in {"ORIGINAL", "PREDICTED"}:
            raise TaskTreeError(f"invalid epistemic axes for task node {node_id}")
        if not isinstance(node.get("title"), str) or not node["title"].strip():
            raise TaskTreeError(f"invalid title for task node {node_id}")
        if not isinstance(node.get("children"), list) or not isinstance(node.get("depends_on"), list):
            raise TaskTreeError(f"invalid graph edges for task node {node_id}")
        if len(set(node["children"])) != len(node["children"]) or len(set(node["depends_on"])) != len(node["depends_on"]):
            raise TaskTreeError(f"duplicate graph edge for task node {node_id}")
        if not isinstance(node.get("approved"), bool) or not isinstance(node.get("evidence"), list):
            raise TaskTreeError(f"invalid approval/evidence state for task node {node_id}")
        observations = node.get("resource_observations", [])
        if not isinstance(observations, list) or len(observations) > 16:
            raise TaskTreeError(f"invalid resource observations for task node {node_id}")
        for observation in observations:
            self._validate_resource_observation(observation)
        _json_copy(node, "task node")

    @staticmethod
    def _validate_resource_observation(observation: Any) -> None:
        if not isinstance(observation, dict) or observation.get("schema_version") != 1:
            raise TaskTreeError("resource observation has an unsupported schema")
        observed_at = observation.get("observed_at_unix")
        if (isinstance(observed_at, bool) or not isinstance(observed_at, (int, float))
                or not math.isfinite(float(observed_at)) or observed_at < 0):
            raise TaskTreeError("resource observation timestamp is invalid")
        if observation.get("scope") != "host_observed_turn_cost" or observation.get("unknown_is_zero") is not False:
            raise TaskTreeError("resource observation provenance/scope is invalid")
        metrics = observation.get("metrics")
        if not isinstance(metrics, dict) or not 1 <= len(metrics) <= 32:
            raise TaskTreeError("resource observation metrics are invalid")
        for name, metric in metrics.items():
            if not isinstance(name, str) or not name or len(name) > 64 or not isinstance(metric, dict):
                raise TaskTreeError("resource observation metric identity is invalid")
            status = metric.get("status")
            if not isinstance(status, str) or status not in {"MEASURED", "ESTIMATED", "UNAVAILABLE"}:
                raise TaskTreeError(f"resource metric {name} has an invalid measurement status")
            value = metric.get("value")
            if status == "UNAVAILABLE":
                if value is not None:
                    raise TaskTreeError(f"unavailable resource metric {name} must not have a value")
            elif (isinstance(value, bool) or not isinstance(value, (int, float))
                  or not math.isfinite(float(value)) or value < 0):
                raise TaskTreeError(f"resource metric {name} must have a finite non-negative value")
            for field in ("unit", "source", "scope"):
                field_value = metric.get(field)
                if not isinstance(field_value, str) or not field_value or len(field_value) > 96:
                    raise TaskTreeError(f"resource metric {name} has invalid {field}")
            reason = metric.get("reason")
            if reason is not None and (not isinstance(reason, str) or len(reason) > 160):
                raise TaskTreeError(f"resource metric {name} has an invalid unavailable reason")
        _json_copy(observation, "resource observation")

    def _load_snapshot(self, snapshot: dict[str, Any]) -> None:
        if snapshot.get("schema_version") != self.SCHEMA_VERSION:
            raise TaskTreeError("unsupported task-tree schema version")
        next_id, revision = snapshot.get("next_id"), snapshot.get("revision")
        nodes, events = snapshot.get("nodes"), snapshot.get("events", [])
        if isinstance(next_id, bool) or not isinstance(next_id, int) or next_id < 1:
            raise TaskTreeError("invalid task-tree next_id")
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            raise TaskTreeError("invalid task-tree revision")
        if not isinstance(nodes, dict) or len(nodes) > self.max_nodes:
            raise TaskTreeError("invalid task-tree node collection")
        if not isinstance(events, list) or len(events) > self.MAX_EVENTS:
            raise TaskTreeError("invalid task-tree audit events")
        self._nodes = copy.deepcopy(nodes)
        for node in self._nodes.values():
            if isinstance(node, dict):
                node.setdefault("resource_observations", [])
        for node_id, node in self._nodes.items():
            self._validate_node(node_id, node)
        for node_id, node in self._nodes.items():
            parent_id = node["parent_id"]
            if parent_id is not None and (parent_id not in self._nodes or node_id not in self._nodes[parent_id]["children"]):
                raise TaskTreeError(f"broken parent reference for {node_id}")
            for child_id in node["children"]:
                if child_id not in self._nodes or self._nodes[child_id]["parent_id"] != node_id:
                    raise TaskTreeError(f"broken child reference for {node_id}")
            for dependency in node["depends_on"]:
                if dependency not in self._nodes or self._nodes[dependency]["tree_id"] != node["tree_id"]:
                    raise TaskTreeError(f"invalid dependency {dependency} for {node_id}")
        for node_id, node in self._nodes.items():
            current = node_id
            visited: set[str] = set()
            while self._nodes[current]["parent_id"] is not None:
                if current in visited:
                    raise TaskTreeError("task hierarchy contains a parent cycle")
                visited.add(current)
                current = self._nodes[current]["parent_id"]
            if node["tree_id"] != current:
                raise TaskTreeError(f"task tree id does not match root for {node_id}")
        self._next_id = next_id
        self._revision = revision
        self._events = copy.deepcopy(events)
        self._validate_acyclic()
        self._refresh_states()

    def _new_id(self) -> str:
        task_id = f"T{self._next_id:08d}"
        self._next_id += 1
        return task_id

    def _event(self, event: str, node_id: str | None = None,
               details: dict[str, Any] | None = None, *, revision: int | None = None) -> None:
        event_revision = self._revision if revision is None else revision
        self._events.append({
            "revision": event_revision, "event": event, "node_id": node_id,
            "details": _json_copy(details or {}, "event details"), "at_unix": time.time(),
        })
        self._events = self._events[-self.MAX_EVENTS:]

    def _save(self) -> None:
        if self.store is not None:
            self.store.save_snapshot(self.SNAPSHOT_NAME, self.snapshot())

    @contextmanager
    def _mutation(self, event: str, *, node_id: str | None = None,
                  details: dict[str, Any] | None = None,
                  record_event: bool = True) -> Iterator[None]:
        with self._lock:
            backup = (copy.deepcopy(self._nodes), self._next_id, self._revision, copy.deepcopy(self._events))
            try:
                yield
                self._refresh_states()
                self._revision += 1
                if record_event:
                    self._event(event, node_id, details)
                self._save()
            except BaseException:
                self._nodes, self._next_id, self._revision, self._events = backup
                raise

    def _node(self, node_id: str) -> dict[str, Any]:
        try:
            return self._nodes[node_id]
        except KeyError as exc:
            raise KeyError(f"unknown task node: {node_id}") from exc

    def _root_id(self, node_id: str) -> str:
        node = self._node(node_id)
        while node["parent_id"] is not None:
            node = self._node(node["parent_id"])
        return node["id"]

    def _subtree_ids(self, node_id: str) -> list[str]:
        self._node(node_id)
        result, stack, seen = [], [node_id], set()
        while stack:
            current = stack.pop()
            if current in seen:
                raise TaskTreeError("cycle detected in parent/child hierarchy")
            seen.add(current)
            result.append(current)
            stack.extend(reversed(self._node(current)["children"]))
        return result

    def _validate_acyclic(self) -> None:
        color: dict[str, int] = {}
        def visit(node_id: str) -> None:
            mark = color.get(node_id, 0)
            if mark == 1:
                raise TaskTreeError("dependency graph contains a cycle")
            if mark == 2:
                return
            color[node_id] = 1
            for dep in self._node(node_id)["depends_on"]:
                visit(dep)
            color[node_id] = 2
        for node_id in self._nodes:
            visit(node_id)

    def _would_dependency_cycle(self, node_id: str, dependency_id: str) -> bool:
        stack, seen = [dependency_id], set()
        while stack:
            current = stack.pop()
            if current == node_id:
                return True
            if current not in seen:
                seen.add(current)
                stack.extend(self._node(current)["depends_on"])
        return False

    def _refresh_states(self) -> None:
        for _ in range(max(1, len(self._nodes) + 1)):
            changed = False
            for node in self._nodes.values():
                if node["status"] in TERMINAL_STATES or node["status"] == "ACTIVE":
                    continue
                previous = (node["status"], node.get("block_reason"))
                if node.get("manual_block_reason"):
                    node["status"] = "BLOCKED"
                    node["block_reason"] = node["manual_block_reason"]
                else:
                    parent = self._nodes.get(node["parent_id"]) if node["parent_id"] else None
                    if parent and parent["status"] in {"CANCELLED", "BLOCKED"}:
                        node["status"] = "BLOCKED"
                        node["block_reason"] = f"parent:{parent['id']}"
                    else:
                        dependencies = [self._node(dep) for dep in node["depends_on"]]
                        blocked = next((dep for dep in dependencies if dep["status"] in {"BLOCKED", "CANCELLED"}), None)
                        pending = any(dep["status"] not in {"COMPLETED", "SKIPPED"} for dep in dependencies)
                        children = [self._node(child) for child in node["children"]]
                        child_blocked = next((child for child in children if child["status"] in {"BLOCKED", "CANCELLED"}), None)
                        child_pending = any(child["status"] not in {"COMPLETED", "SKIPPED"} for child in children)
                        if blocked:
                            node["status"], node["block_reason"] = "BLOCKED", f"dependency:{blocked['id']}"
                        elif pending:
                            node["status"], node["block_reason"] = "WAITING", None
                        elif child_blocked:
                            node["status"], node["block_reason"] = "BLOCKED", f"child:{child_blocked['id']}"
                        elif child_pending or not node["approved"]:
                            node["status"], node["block_reason"] = "PLANNED", None
                        else:
                            node["status"], node["block_reason"] = "READY", None
                changed |= previous != (node["status"], node.get("block_reason"))
            if not changed:
                break

    def create_root(self, title: str, *, goal: str = "",
                    success_criteria: dict[str, Any] | None = None,
                    priority: int = 50, source_kind: str = "host_plan",
                    approved: bool = True, reality: str = "INTENT",
                    interpretation: str = "ORIGINAL") -> dict[str, Any]:
        return self._create_node(None, title, goal=goal, success_criteria=success_criteria,
                                 priority=priority, source_kind=source_kind, approved=approved,
                                 reality=reality, interpretation=interpretation, event="root_created")

    def create_plan(
        self,
        title: str,
        tasks: list[dict[str, Any]],
        *,
        goal: str = "",
        success_criteria: dict[str, Any] | None = None,
        priority: int = 50,
        source_kind: str = "host_plan",
    ) -> dict[str, Any]:
        """Atomically create one root and its flat child task DAG in one save.

        Each task requires a unique key/title. `depends_on` references task keys
        in this batch, which permits forward references and parallel branches.
        This is the low-write-latency path used for per-turn planning.
        """
        if not isinstance(tasks, list) or len(tasks) > self.MAX_CHILDREN:
            raise ValueError("tasks must be a list within the child limit")
        if not isinstance(title, str) or not title.strip() or len(title) > 200:
            raise ValueError("title must be a non-empty string up to 200 characters")
        if not isinstance(goal, str) or len(goal) > 4000:
            raise ValueError("goal must be text up to 4000 characters")
        if isinstance(priority, bool) or not isinstance(priority, int) or not 0 <= priority <= 100:
            raise ValueError("priority must be an integer in [0, 100]")
        if not isinstance(source_kind, str) or not source_kind or len(source_kind) > 80:
            raise ValueError("source_kind must be non-empty text up to 80 characters")
        root_criteria = _json_copy(success_criteria or {}, "success_criteria")
        if not isinstance(root_criteria, dict):
            raise TypeError("success_criteria must be an object")

        prepared: list[dict[str, Any]] = []
        keys: set[str] = set()
        for index, raw in enumerate(tasks):
            if not isinstance(raw, dict):
                raise TypeError(f"task {index} must be an object")
            key = raw.get("key")
            child_title = raw.get("title")
            if not isinstance(key, str) or not key.strip() or len(key) > 80 or key in keys:
                raise ValueError(f"task {index} key must be unique non-empty text up to 80 characters")
            if not isinstance(child_title, str) or not child_title.strip() or len(child_title) > 200:
                raise ValueError(f"task {key} title must be non-empty text up to 200 characters")
            child_goal = raw.get("goal", "")
            if not isinstance(child_goal, str) or len(child_goal) > 4000:
                raise ValueError(f"task {key} goal must be text up to 4000 characters")
            approved = raw.get("approved", True)
            if not isinstance(approved, bool):
                raise TypeError(f"task {key} approved must be boolean")
            child_priority = raw.get("priority", 50)
            if isinstance(child_priority, bool) or not isinstance(child_priority, int) or not 0 <= child_priority <= 100:
                raise ValueError(f"task {key} priority must be an integer in [0, 100]")
            risk = raw.get("risk", "medium")
            stage = raw.get("stage", "EXECUTE")
            if risk not in {"low", "medium", "high", "critical"} or stage not in STAGES:
                raise ValueError(f"task {key} has invalid risk or stage")
            reality = raw.get("reality", "INTENT")
            interpretation = raw.get("interpretation", "ORIGINAL")
            if reality not in {"INTENT", "HYPOTHETICAL"} or interpretation not in {"ORIGINAL", "PREDICTED"}:
                raise ValueError(f"task {key} has invalid epistemic axes")
            task_source = raw.get("source_kind", source_kind)
            if not isinstance(task_source, str) or not task_source or len(task_source) > 80:
                raise ValueError(f"task {key} source_kind must be non-empty text up to 80 characters")
            estimated = _nonnegative_number(raw.get("estimated_cost", 0.0), f"task {key} estimated_cost")
            criteria = _json_copy(raw.get("success_criteria") or {}, f"task {key} success_criteria")
            action = raw.get("action")
            action_copy = _json_copy(action, f"task {key} action") if action is not None else None
            if not isinstance(criteria, dict) or (action_copy is not None and not isinstance(action_copy, dict)):
                raise TypeError(f"task {key} criteria/action must be objects")
            refs: dict[str, list[str]] = {}
            for field in ("capability_refs", "memory_refs", "artifact_refs"):
                values = raw.get(field, [])
                if not isinstance(values, (list, tuple)) or len(values) > 64 or any(
                    not isinstance(value, str) or not value.strip() or len(value) > 200 for value in values
                ):
                    raise ValueError(f"task {key} {field} must contain at most 64 non-empty identifiers")
                refs[field] = list(dict.fromkeys(values))
            dependencies = raw.get("depends_on", [])
            if not isinstance(dependencies, (list, tuple)) or len(dependencies) > self.MAX_CHILDREN:
                raise ValueError(f"task {key} depends_on must be a bounded sequence")
            if any(not isinstance(value, str) for value in dependencies):
                raise ValueError(f"task {key} dependencies must be task keys")
            keys.add(key)
            prepared.append({
                "key": key, "title": child_title.strip(), "goal": child_goal.strip(),
                "approved": approved, "priority": child_priority, "risk": risk,
                "stage": stage, "reality": reality, "interpretation": interpretation,
                "source_kind": task_source, "estimated_cost": estimated,
                "success_criteria": criteria, "action": action_copy,
                "refs": refs, "dependency_keys": list(dict.fromkeys(dependencies)),
            })
        for row in prepared:
            unknown = set(row["dependency_keys"]) - keys
            if unknown:
                raise TaskTreeError(f"task {row['key']} has unknown dependencies: {sorted(unknown)}")
            if row["key"] in row["dependency_keys"]:
                raise TaskTreeError(f"task {row['key']} cannot depend on itself")

        # Validate the batch DAG before allocating persistent identifiers.
        graph = {row["key"]: row["dependency_keys"] for row in prepared}
        colors: dict[str, int] = {}
        def visit(key: str) -> None:
            mark = colors.get(key, 0)
            if mark == 1:
                raise TaskTreeError("task batch dependencies contain a cycle")
            if mark == 2:
                return
            colors[key] = 1
            for dependency in graph[key]:
                visit(dependency)
            colors[key] = 2
        for key in graph:
            visit(key)

        with self._mutation("plan_created", details={"title": title.strip(), "task_count": len(prepared)}):
            if len(self._nodes) + len(prepared) + 1 > self.max_nodes:
                raise MemoryError("task tree node capacity reached")
            root_id = self._new_id()
            now = time.time()
            self._nodes[root_id] = {
                "id": root_id, "tree_id": root_id, "parent_id": None,
                "children": [], "depends_on": [], "title": title.strip(),
                "goal": goal.strip(), "success_criteria": root_criteria,
                "status": "PLANNED", "stage": "PLAN", "priority": priority,
                "risk": "low", "estimated_cost": 0.0, "actual_cost": 0.0,
                "evidence": [], "block_reason": None, "manual_block_reason": None,
                "attempts": 0, "revision": 1, "approved": True,
                "approval_evidence": None, "reality": "INTENT",
                "interpretation": "ORIGINAL", "source_kind": source_kind,
                "action": None, "capability_refs": [], "memory_refs": [],
                "artifact_refs": [], "execution_authorized": False,
                "created_at": now, "updated_at": now,
            }
            ids = {row["key"]: self._new_id() for row in prepared}
            for row in prepared:
                dependencies = [ids[key] for key in row["dependency_keys"]]
                node_id = ids[row["key"]]
                self._nodes[node_id] = {
                    "id": node_id, "tree_id": root_id, "parent_id": root_id,
                    "children": [], "depends_on": dependencies,
                    "title": row["title"], "goal": row["goal"],
                    "success_criteria": row["success_criteria"], "status": "PLANNED",
                    "stage": row["stage"], "priority": row["priority"], "risk": row["risk"],
                    "estimated_cost": row["estimated_cost"], "actual_cost": 0.0,
                    "evidence": [], "block_reason": None, "manual_block_reason": None,
                    "attempts": 0, "revision": 1, "approved": row["approved"],
                    "approval_evidence": None, "reality": row["reality"],
                    "interpretation": row["interpretation"], "source_kind": row["source_kind"],
                    "action": row["action"], "capability_refs": row["refs"]["capability_refs"],
                    "memory_refs": row["refs"]["memory_refs"], "artifact_refs": row["refs"]["artifact_refs"],
                    "execution_authorized": False, "created_at": now, "updated_at": now,
                }
                self._nodes[root_id]["children"].append(node_id)
            self._refresh_states()
            self._event("plan_created", root_id, {
                "title": title.strip(), "task_count": len(prepared),
                "task_keys": list(ids),
            }, revision=self._revision + 1)
        return {"root": self.get(root_id), "tasks": {key: self.get(value) for key, value in ids.items()}}

    def add_task(self, parent_id: str, title: str, *, goal: str = "",
                 success_criteria: dict[str, Any] | None = None,
                 depends_on: list[str] | tuple[str, ...] = (), priority: int = 50,
                 risk: str = "medium", estimated_cost: float = 0.0,
                 stage: str = "EXECUTE", approved: bool = True,
                 reality: str = "INTENT", interpretation: str = "ORIGINAL",
                 source_kind: str = "host_plan", action: dict[str, Any] | None = None,
                 capability_refs: list[str] | tuple[str, ...] = (),
                 memory_refs: list[str] | tuple[str, ...] = (),
                 artifact_refs: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
        return self._create_node(
            parent_id, title, goal=goal, success_criteria=success_criteria,
            depends_on=depends_on, priority=priority, risk=risk,
            estimated_cost=estimated_cost, stage=stage, approved=approved,
            reality=reality, interpretation=interpretation, source_kind=source_kind,
            action=action, capability_refs=capability_refs,
            memory_refs=memory_refs, artifact_refs=artifact_refs, event="node_created",
        )

    def _create_node(self, parent_id: str | None, title: str, *, goal: str,
                     success_criteria: dict[str, Any] | None, priority: int,
                     source_kind: str, approved: bool, reality: str, interpretation: str,
                     event: str, depends_on: list[str] | tuple[str, ...] = (),
                     risk: str = "medium", estimated_cost: float = 0.0,
                     stage: str = "PLAN", action: dict[str, Any] | None = None,
                     capability_refs: list[str] | tuple[str, ...] = (),
                     memory_refs: list[str] | tuple[str, ...] = (),
                     artifact_refs: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
        if not isinstance(title, str) or not title.strip() or len(title) > 200:
            raise ValueError("title must be a non-empty string up to 200 characters")
        if not isinstance(goal, str) or len(goal) > 4000:
            raise ValueError("goal must be text up to 4000 characters")
        if not isinstance(approved, bool):
            raise TypeError("approved must be boolean")
        if isinstance(priority, bool) or not isinstance(priority, int) or not 0 <= priority <= 100:
            raise ValueError("priority must be an integer in [0, 100]")
        if risk not in {"low", "medium", "high", "critical"} or stage not in STAGES:
            raise ValueError("invalid risk or task stage")
        if reality not in {"INTENT", "HYPOTHETICAL"} or interpretation not in {"ORIGINAL", "PREDICTED"}:
            raise ValueError("invalid task epistemic axes")
        if not isinstance(source_kind, str) or not source_kind or len(source_kind) > 80:
            raise ValueError("source_kind must be non-empty text up to 80 characters")
        estimated = _nonnegative_number(estimated_cost, "estimated_cost")
        criteria = _json_copy(success_criteria or {}, "success_criteria")
        if not isinstance(criteria, dict):
            raise TypeError("success_criteria must be an object")
        action_copy = _json_copy(action, "action") if action is not None else None
        if action_copy is not None and not isinstance(action_copy, dict):
            raise TypeError("action must be an object")
        refs: dict[str, list[str]] = {}
        for name, values in (("capability_refs", capability_refs), ("memory_refs", memory_refs),
                             ("artifact_refs", artifact_refs)):
            if not isinstance(values, (list, tuple)) or len(values) > 64 or any(
                not isinstance(value, str) or not value.strip() or len(value) > 200 for value in values
            ):
                raise ValueError(f"{name} must contain at most 64 non-empty text identifiers")
            refs[name] = list(dict.fromkeys(values))
        if not isinstance(depends_on, (list, tuple)) or len(depends_on) > self.MAX_CHILDREN:
            raise ValueError("depends_on must be a bounded sequence")
        with self._mutation(event, details={"title": title.strip()}, record_event=False):
            if len(self._nodes) >= self.max_nodes:
                raise MemoryError("task tree node capacity reached")
            parent = self._node(parent_id) if parent_id is not None else None
            if parent and parent["status"] in TERMINAL_STATES | {"ACTIVE"}:
                raise TaskTreeError("cannot add children to an active or terminal parent")
            if parent and len(parent["children"]) >= self.MAX_CHILDREN:
                raise MemoryError("task parent child capacity reached")
            tree_id = parent["tree_id"] if parent else None
            dependencies = list(dict.fromkeys(depends_on))
            for dep_id in dependencies:
                dep = self._node(dep_id)
                if parent is None or dep["tree_id"] != tree_id:
                    raise TaskTreeError("dependencies cannot cross task trees")
            node_id = self._new_id()
            if parent is None:
                tree_id = node_id
            node = {
                "id": node_id, "tree_id": tree_id, "parent_id": parent_id,
                "children": [], "depends_on": dependencies,
                "title": title.strip(), "goal": goal.strip(), "success_criteria": criteria,
                "status": "PLANNED", "stage": stage, "priority": priority, "risk": risk,
                "estimated_cost": estimated, "actual_cost": 0.0, "evidence": [],
                "resource_observations": [],
                "block_reason": None, "manual_block_reason": None, "attempts": 0,
                "revision": 1, "approved": approved, "approval_evidence": None,
                "reality": reality, "interpretation": interpretation, "source_kind": source_kind,
                "action": action_copy, "capability_refs": refs["capability_refs"],
                "memory_refs": refs["memory_refs"], "artifact_refs": refs["artifact_refs"],
                "execution_authorized": False, "created_at": time.time(), "updated_at": time.time(),
            }
            self._nodes[node_id] = node
            if parent is not None:
                parent["children"].append(node_id)
                parent["revision"] += 1
                parent["updated_at"] = time.time()
            self._refresh_states()
            self._event(event, node_id, {"title": title.strip(), "source_kind": source_kind},
                        revision=self._revision + 1)
        return self.get(node_id)

    def get(self, node_id: str) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._node(node_id))

    def nodes(self, root_id: str) -> list[dict[str, Any]]:
        with self._lock:
            if self._root_id(root_id) != root_id:
                raise TaskTreeError("nodes() requires a root task id")
            return [copy.deepcopy(self._node(key)) for key in self._subtree_ids(root_id)]

    def ready_tasks(self, root_id: str, *, leaf_only: bool = True) -> list[dict[str, Any]]:
        with self._lock:
            if self._root_id(root_id) != root_id:
                raise TaskTreeError("ready_tasks() requires a root task id")
            rows = [self._node(key) for key in self._subtree_ids(root_id)]
            rows = [row for row in rows if row["status"] == "READY" and row["approved"]
                    and (not leaf_only or not row["children"])]
            rows.sort(key=lambda row: (-row["priority"], row["created_at"], row["id"]))
            return copy.deepcopy(rows)

    def add_dependency(self, node_id: str, dependency_id: str) -> dict[str, Any]:
        with self._mutation("dependency_added", node_id=node_id, details={"dependency": dependency_id}):
            node, dep = self._node(node_id), self._node(dependency_id)
            if node["status"] in TERMINAL_STATES | {"ACTIVE"}:
                raise TaskTreeError("cannot modify dependencies of an active or terminal task")
            if node["tree_id"] != dep["tree_id"]:
                raise TaskTreeError("dependencies cannot cross task trees")
            if dependency_id == node_id or self._would_dependency_cycle(node_id, dependency_id):
                raise TaskTreeError("dependency would create a cycle")
            if dependency_id not in node["depends_on"]:
                node["depends_on"].append(dependency_id)
                node["revision"] += 1
                node["updated_at"] = time.time()
        return self.get(node_id)

    def remove_dependency(self, node_id: str, dependency_id: str) -> dict[str, Any]:
        with self._mutation("dependency_removed", node_id=node_id, details={"dependency": dependency_id}):
            node = self._node(node_id)
            if dependency_id not in node["depends_on"]:
                raise TaskTreeError("dependency does not exist")
            node["depends_on"].remove(dependency_id)
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def move(self, node_id: str, new_parent_id: str) -> dict[str, Any]:
        with self._mutation("node_moved", node_id=node_id, details={"new_parent": new_parent_id}):
            node, parent = self._node(node_id), self._node(new_parent_id)
            if node["status"] in TERMINAL_STATES | {"ACTIVE"}:
                raise TaskTreeError("active or terminal tasks cannot be moved")
            if parent["status"] in TERMINAL_STATES | {"ACTIVE"}:
                raise TaskTreeError("cannot move tasks under an active or terminal parent")
            if node["parent_id"] is None:
                raise TaskTreeError("root nodes cannot be moved")
            if node["tree_id"] != parent["tree_id"]:
                raise TaskTreeError("nodes cannot move across task trees")
            if new_parent_id in self._subtree_ids(node_id):
                raise TaskTreeError("parent move would create a hierarchy cycle")
            if len(parent["children"]) >= self.MAX_CHILDREN:
                raise MemoryError("new parent child capacity reached")
            old_parent = self._node(node["parent_id"])
            if old_parent["status"] in TERMINAL_STATES | {"ACTIVE"}:
                raise TaskTreeError("cannot remove a child from an active or terminal parent")
            old_parent["children"].remove(node_id)
            old_parent["revision"] += 1
            old_parent["updated_at"] = time.time()
            parent["children"].append(node_id)
            parent["revision"] += 1
            parent["updated_at"] = time.time()
            node["parent_id"] = new_parent_id
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def delete_subtree(self, node_id: str, *, reason: str) -> list[str]:
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            raise ValueError("deletion reason must be non-empty text up to 500 characters")
        deleted: list[str] = []
        with self._mutation("subtree_deleted", node_id=node_id, details={"reason": reason.strip()}):
            node = self._node(node_id)
            if node["parent_id"] is None:
                raise TaskTreeError("a root task cannot be deleted as a subtree")
            parent = self._node(node["parent_id"])
            if parent["status"] in TERMINAL_STATES | {"ACTIVE"}:
                raise TaskTreeError("cannot edit the children of an active or terminal parent")
            deleted = self._subtree_ids(node_id)
            deleting = set(deleted)
            if any(self._node(key)["status"] in {"ACTIVE", "COMPLETED"} for key in deleted):
                raise TaskTreeError("active or completed nodes cannot be deleted")
            for other_id, other in self._nodes.items():
                if other_id not in deleting and any(dep in deleting for dep in other["depends_on"]):
                    raise TaskTreeError(f"cannot delete a node still required by {other_id}")
            self._node(node["parent_id"])["children"].remove(node_id)
            for key in deleted:
                del self._nodes[key]
        return deleted

    def approve(self, node_id: str, *, evidence: dict[str, Any]) -> dict[str, Any]:
        data = _json_copy(evidence, "approval evidence")
        if not isinstance(data, dict) or not data:
            raise ValueError("approval requires non-empty evidence")
        with self._mutation("plan_approved", node_id=node_id):
            node = self._node(node_id)
            if node["approved"]:
                raise TaskTreeError("task is already approved")
            if node["source_kind"] == "model_proposal" and node["reality"] != "HYPOTHETICAL":
                raise TaskTreeError("model proposal epistemic type is invalid")
            node["approved"] = True
            node["approval_evidence"] = data
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def activate(self, node_id: str) -> dict[str, Any]:
        with self._mutation("node_activated", node_id=node_id):
            node = self._node(node_id)
            if node["status"] != "READY" or not node["approved"]:
                raise TaskTreeError(f"task is not ready for activation: {node['status']}")
            if node["children"] and any(
                self._node(child)["status"] not in {"COMPLETED", "SKIPPED"}
                for child in node["children"]
            ):
                raise TaskTreeError("grouping nodes cannot activate while child tasks remain")
            node["status"] = "ACTIVE"
            node["attempts"] += 1
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def block(self, node_id: str, *, reason: str) -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            raise ValueError("block reason must be non-empty text up to 500 characters")
        with self._mutation("node_blocked", node_id=node_id, details={"reason": reason.strip()}):
            node = self._node(node_id)
            if node["status"] in TERMINAL_STATES:
                raise TaskTreeError("terminal nodes cannot be blocked")
            node["manual_block_reason"] = reason.strip()
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def unblock(self, node_id: str) -> dict[str, Any]:
        with self._mutation("node_unblocked", node_id=node_id):
            node = self._node(node_id)
            if not node.get("manual_block_reason"):
                raise TaskTreeError("task has no manual block to clear")
            node["manual_block_reason"] = None
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def complete_ready(self, node_id: str, *, evidence: dict[str, Any],
                       actual_cost: float | None = None) -> dict[str, Any]:
        """Atomically activate and complete a READY task in one persisted revision."""
        data = _json_copy(evidence, "completion evidence")
        if not isinstance(data, dict) or not data:
            raise ValueError("completion requires non-empty evidence")
        cost = None if actual_cost is None else _nonnegative_number(actual_cost, "actual_cost")
        with self._mutation("node_completed", node_id=node_id, details={"atomic_activation": True}):
            node = self._node(node_id)
            if node["status"] != "READY" or not node["approved"]:
                raise TaskTreeError("only an approved READY task can be atomically completed")
            if node["children"] and any(
                self._node(child)["status"] not in {"COMPLETED", "SKIPPED"}
                for child in node["children"]
            ):
                raise TaskTreeError("grouping task cannot complete while child work remains")
            node["attempts"] += 1
            node["status"] = "COMPLETED"
            node["evidence"].append({"kind": "completion", "data": data, "at_unix": time.time()})
            if cost is not None:
                node["actual_cost"] = cost
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def complete(self, node_id: str, *, evidence: dict[str, Any],
                 actual_cost: float | None = None) -> dict[str, Any]:
        data = _json_copy(evidence, "completion evidence")
        if not isinstance(data, dict) or not data:
            raise ValueError("completion requires non-empty evidence")
        cost = None if actual_cost is None else _nonnegative_number(actual_cost, "actual_cost")
        with self._mutation("node_completed", node_id=node_id):
            node = self._node(node_id)
            if node["status"] != "ACTIVE":
                raise TaskTreeError("only an active task can be completed")
            if node["children"] and any(self._node(child)["status"] not in {"COMPLETED", "SKIPPED"} for child in node["children"]):
                raise TaskTreeError("grouping task cannot complete while child work remains")
            node["status"] = "COMPLETED"
            node["evidence"].append({"kind": "completion", "data": data, "at_unix": time.time()})
            if cost is not None:
                node["actual_cost"] = cost
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def skip(self, node_id: str, *, reason: str, evidence: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            raise ValueError("skip reason must be non-empty text up to 500 characters")
        data = _json_copy(evidence, "skip evidence")
        if not isinstance(data, dict) or not data:
            raise ValueError("skipping requires non-empty evidence")
        with self._mutation("node_skipped", node_id=node_id, details={"reason": reason.strip()}):
            node = self._node(node_id)
            if node["status"] not in {"READY", "PLANNED", "WAITING", "BLOCKED"}:
                raise TaskTreeError("only non-active, non-terminal tasks can be skipped")
            if node["children"] and any(self._node(child)["status"] not in TERMINAL_STATES for child in node["children"]):
                raise TaskTreeError("grouping node cannot be skipped while child work remains")
            node["status"] = "SKIPPED"
            node["evidence"].append({"kind": "skip", "reason": reason.strip(), "data": data, "at_unix": time.time()})
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def cancel(self, node_id: str, *, reason: str) -> dict[str, Any]:
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            raise ValueError("cancel reason must be non-empty text up to 500 characters")
        with self._mutation("node_cancelled", node_id=node_id, details={"reason": reason.strip()}):
            node = self._node(node_id)
            if node["status"] in TERMINAL_STATES or node["status"] == "ACTIVE":
                raise TaskTreeError("active or terminal nodes cannot be cancelled directly")
            node["status"] = "CANCELLED"
            node["block_reason"] = reason.strip()
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def add_actual_cost(self, node_id: str, amount: float) -> dict[str, Any]:
        cost = _nonnegative_number(amount, "cost amount")
        with self._mutation("cost_recorded", node_id=node_id, details={"amount": cost}):
            node = self._node(node_id)
            if node["status"] in TERMINAL_STATES:
                raise TaskTreeError("cannot add cost to a terminal task")
            node["actual_cost"] = round(float(node["actual_cost"]) + cost, 8)
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def record_resource_observation(self, node_id: str, observation: dict[str, Any]) -> dict[str, Any]:
        """Attach one host-measured cost vector without changing task authorization/state."""
        prepared = _json_copy(observation, "resource observation")
        self._validate_resource_observation(prepared)
        with self._mutation(
            "resource_observed", node_id=node_id,
            details={"metric_count": len(prepared["metrics"]), "schema_version": prepared["schema_version"]},
        ):
            node = self._node(node_id)
            rows = list(node.get("resource_observations", []))
            rows.append(prepared)
            node["resource_observations"] = rows[-16:]
            node["revision"] += 1
            node["updated_at"] = time.time()
        return self.get(node_id)

    def latest_resource_observation(self, *, exclude_root_id: str | None = None) -> dict[str, Any] | None:
        """Return the latest host cost vector, excluding a just-created current turn if requested."""
        with self._lock:
            candidates: list[tuple[float, str, dict[str, Any]]] = []
            for node_id, node in self._nodes.items():
                if exclude_root_id is not None and node.get("tree_id") == exclude_root_id:
                    continue
                for observation in node.get("resource_observations", []):
                    candidates.append((float(observation["observed_at_unix"]), node_id, observation))
            if not candidates:
                return None
            _observed_at, node_id, observation = max(candidates, key=lambda row: (row[0], row[1]))
            node = self._node(node_id)
            return {
                "task_id": node_id,
                "tree_id": node["tree_id"],
                "task_title": node["title"],
                "observation": copy.deepcopy(observation),
            }

    def context(self, root_id: str, *, max_nodes: int = 64) -> dict[str, Any]:
        if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or not 1 <= max_nodes <= 256:
            raise ValueError("max_nodes must be in [1, 256]")
        with self._lock:
            if self._root_id(root_id) != root_id:
                raise TaskTreeError("context() requires a root task id")
            ids = self._subtree_ids(root_id)
            truncated = len(ids) > max_nodes
            nodes = []
            for key in ids[:max_nodes]:
                row = self._node(key)
                nodes.append({name: copy.deepcopy(row[name]) for name in (
                    "id", "parent_id", "children", "depends_on", "title", "goal",
                    "success_criteria", "status", "stage", "priority", "risk",
                    "approved", "reality", "interpretation", "source_kind",
                    "action", "block_reason", "revision", "estimated_cost", "actual_cost",
                )} | {
                    "resource_observation_count": len(row.get("resource_observations", [])),
                    "execution_authorized": False,
                })
            return {
                "schema_version": self.SCHEMA_VERSION, "root_id": root_id,
                "revision": self._revision, "nodes": nodes, "truncated": truncated,
                "execution_authorized": False, "approval_is_not_tool_authorization": True,
            }

    def prune_completed_roots(self, *, keep_recent: int = 128) -> list[str]:
        if isinstance(keep_recent, bool) or not isinstance(keep_recent, int) or not 1 <= keep_recent <= 2048:
            raise ValueError("keep_recent must be in [1, 2048]")
        roots = [node for node in self._nodes.values() if node["parent_id"] is None
                 and node["status"] == "COMPLETED"]
        roots.sort(key=lambda row: (row["created_at"], row["id"]), reverse=True)
        obsolete = roots[keep_recent:]
        if not obsolete:
            return []
        removed: list[str] = []
        with self._mutation("completed_roots_pruned", details={"root_count": len(obsolete)}):
            for root in obsolete:
                branch = self._subtree_ids(root["id"])
                if any(self._node(key)["status"] not in TERMINAL_STATES for key in branch):
                    continue
                removed.extend(branch)
            for key in removed:
                self._nodes.pop(key, None)
        return removed

    def roots(self, *, include_terminal: bool = True) -> list[dict[str, Any]]:
        if not isinstance(include_terminal, bool):
            raise TypeError("include_terminal must be boolean")
        with self._lock:
            rows = [node for node in self._nodes.values() if node["parent_id"] is None
                    and (include_terminal or node["status"] not in TERMINAL_STATES)]
            rows.sort(key=lambda row: (row["created_at"], row["id"]))
            return copy.deepcopy(rows)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            counts = {state: 0 for state in sorted(TASK_STATES)}
            for node in self._nodes.values():
                counts[node["status"]] += 1
            return {
                "node_count": len(self._nodes),
                "root_count": sum(node["parent_id"] is None for node in self._nodes.values()),
                "status_counts": counts, "revision": self._revision,
                "execution_authorized": False,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": self.SCHEMA_VERSION, "next_id": self._next_id,
                "revision": self._revision, "nodes": copy.deepcopy(self._nodes),
                "events": copy.deepcopy(self._events),
            }
