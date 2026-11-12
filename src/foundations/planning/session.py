"""Read-only planning session combining a task DAG with incremental source context.

The session follows a Plan-before-Build workflow. It can inspect, propose, persist,
approve and reprioritize plans, but intentionally has no execute method that can
invoke tools or side effects.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.foundations.memory.store import MemoryStore
from src.foundations.planning.repository_map import RepositoryMap
from src.foundations.planning.task_tree import TaskTree, TaskTreeError


class PlanningPermissionError(PermissionError):
    """Planning approval is not permission to execute a task."""


class DevelopmentPlanningSession:
    """Compose TaskTree and RepositoryMap into a reusable Plan-mode API."""

    def __init__(
        self,
        project_root: str | Path,
        *,
        store: MemoryStore | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.store = store
        self.task_tree = TaskTree(store=store)
        self.repository_map = RepositoryMap(self.project_root, store=store)

    def create_plan(
        self,
        title: str,
        tasks: list[dict[str, Any]],
        *,
        goal: str = "",
        success_criteria: dict[str, Any] | None = None,
        priority: int = 50,
        repository_query: str | None = None,
        repository_map_bytes: int = 8192,
    ) -> dict[str, Any]:
        """Index changed source files and create a persistent plan in one graph save."""
        map_report = self.repository_map.rebuild()
        plan = self.task_tree.create_plan(
            title, tasks, goal=goal,
            success_criteria=success_criteria, priority=priority,
        )
        query = repository_query or " ".join((title, goal))
        source_context = self.repository_map.query(
            query, limit=24, max_bytes=repository_map_bytes,
        )
        return {
            "mode": "PLAN",
            "plan": plan,
            "repository_map": source_context,
            "repository_map_refresh": map_report,
            "execution_authorized": False,
            "build_requires_separate_host_execution": True,
        }

    def task_context(
        self,
        root_id: str,
        task_id: str,
        *,
        repository_query: str | None = None,
        max_nodes: int = 64,
        repository_map_bytes: int = 8192,
    ) -> dict[str, Any]:
        """Return one task's local graph context and relevant source map."""
        root = self.task_tree.get(root_id)
        task = self.task_tree.get(task_id)
        if root["parent_id"] is not None or task["tree_id"] != root_id:
            raise TaskTreeError("task does not belong to the supplied plan root")
        map_refresh = self.repository_map.rebuild()
        query = repository_query or " ".join((task["title"], task["goal"]))
        return {
            "mode": "PLAN",
            "plan": self.task_tree.context(root_id, max_nodes=max_nodes),
            "active_task": task,
            "repository_map": self.repository_map.query(
                query, limit=16, max_bytes=repository_map_bytes,
            ),
            "repository_map_refresh": map_refresh,
            "execution_authorized": False,
        }

    def approve_task(self, task_id: str, *, evidence: dict[str, Any]) -> dict[str, Any]:
        """Approve a plan proposal only; this never enables runtime actions."""
        return self.task_tree.approve(task_id, evidence=evidence)

    def execute(self, task_id: str) -> None:
        """Fail closed: use a separate host-owned execution controller."""
        self.task_tree.get(task_id)
        raise PlanningPermissionError(
            "DevelopmentPlanningSession is read-only; execution requires a separate host capability grant"
        )
