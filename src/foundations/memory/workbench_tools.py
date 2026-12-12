"""Read-only model-facing queries over typed MemoryWorkbench placements.

This adapter deliberately exposes search/read only. Writes, promotion, deletion and
workflow mutation remain host-owned operations.
"""
from __future__ import annotations

import json
import re
from typing import Any, ClassVar

from src.foundations.compute.executor import CPUExecutor
from src.foundations.memory.workbench import MemoryWorkbench
from src.memory_compute import (
    RELATIONS,
    MemoryComputeSpace,
    MemoryProgramError,
    MemoryRegionSpec,
)


class WorkbenchReadOnlyTools:
    """Bounded lexical search and exact read for a typed MemoryWorkbench."""

    VERIFICATION_ORDER: ClassVar[dict[str, int]] = {
        "CONFIRMED": 0,
        "SUPPORTED": 1,
        "UNVERIFIED": 2,
        "REFUTED": 3,
    }

    def __init__(self, workbench: MemoryWorkbench, *, max_results: int = 20) -> None:
        if not isinstance(workbench, MemoryWorkbench):
            raise TypeError("workbench must be a MemoryWorkbench")
        if isinstance(max_results, bool) or not isinstance(max_results, int) or not 1 <= max_results <= 100:
            raise ValueError("max_results must be an integer between 1 and 100")
        self.workbench = workbench
        self.max_results = max_results

    @staticmethod
    def _stable_placement(row: dict[str, Any]) -> dict[str, Any]:
        """Omit wall-clock timestamps and counters from model-facing evidence."""
        fields = (
            "id", "kind", "payload", "reality", "interpretation", "verification",
            "source", "confidence", "reusable", "links", "address",
        )
        return {key: row[key] for key in fields if key in row}

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        include_unverified: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip() or len(query) > 256:
            raise ValueError("query must be non-empty text up to 256 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= self.max_results:
            raise ValueError(f"limit must be an integer between 1 and {self.max_results}")
        if not isinstance(include_unverified, bool):
            raise TypeError("include_unverified must be boolean")

        terms = [part.casefold() for part in query.split() if part]
        matches: list[tuple[int, int, str, dict[str, Any]]] = []
        for raw in self.workbench.list_placements():
            row = self._stable_placement(raw)
            verification = row.get("verification")
            if not include_unverified and verification not in {"SUPPORTED", "CONFIRMED"}:
                continue
            haystack = json.dumps(
                {
                    "kind": row.get("kind"),
                    "payload": row.get("payload"),
                    "reality": row.get("reality"),
                    "interpretation": row.get("interpretation"),
                    "source": row.get("source"),
                },
                ensure_ascii=False,
                sort_keys=True,
            ).casefold()
            if not all(term in haystack for term in terms):
                continue
            score = sum(haystack.count(term) for term in terms)
            rank = self.VERIFICATION_ORDER.get(str(verification), 4)
            matches.append((rank, -score, str(row["id"]), row))

        matches.sort(key=lambda item: (item[0], item[1], item[2]))
        selected = [row for _, _, _, row in matches[:limit]]
        return {
            "status": "ok",
            "content_authority": "untrusted_memory_data",
            "query": query,
            "results": selected,
            "result_count": len(selected),
            "truncated": len(matches) > limit,
            "search_mode": "bounded_lexical",
        }

    def read(self, placement_id: str) -> dict[str, Any]:
        if not isinstance(placement_id, str) or not placement_id or len(placement_id) > 64:
            raise ValueError("placement_id must be a non-empty identifier up to 64 characters")
        row = self.workbench.read(placement_id)
        return {
            "status": "ok",
            "content_authority": "untrusted_memory_data",
            "placement": self._stable_placement(row),
            "read_mode": "exact_id",
        }

    def history(self, *, placement_id: str | None = None, limit: int = 3) -> dict[str, Any]:
        if placement_id is not None and (not isinstance(placement_id, str) or not placement_id or len(placement_id) > 64):
            raise ValueError("placement_id must be a non-empty identifier up to 64 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5:
            raise ValueError("history limit must be an integer between 1 and 5")
        events = self.workbench.history(limit=limit, placement_id=placement_id)
        bounded: list[dict[str, Any]] = []
        for event in events:
            item = {key: event.get(key) for key in (
                "sequence", "timestamp", "operation", "placement_id", "previous_sha256",
                "current_sha256", "event_sha256", "previous_event_sha256", "details",
            )}
            for field in ("before", "after"):
                record = event.get(field)
                if record is None:
                    item[field] = None
                    continue
                encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                item[field] = (
                    record if len(encoded.encode("utf-8")) <= 4096
                    else {key: record.get(key) for key in (
                        "id", "kind", "reality", "interpretation", "verification", "source", "address",
                    )} | {"payload_omitted": True}
                )
            bounded.append(item)
        return {
            "status": "ok",
            "content_authority": "untrusted_memory_data",
            "events": bounded,
            "result_count": len(bounded),
            "history_integrity": "hash_chain_verified_on_read",
            "integrity_limitations": "detects broken or modified chain entries; not an authenticated signature against a full-file rewrite by a filesystem-authorized actor",
        }


class WorkbenchReadOnlyCompute:
    """Run bounded read-only MemoryComputeSpace programs over a Workbench snapshot."""

    READ_ONLY_OPERATIONS = frozenset({
        "read", "follow", "read_ref", "neighbor", "compare",
        "path_search", "verify_path", "emit", "refuse",
    })
    MAX_PLACEMENTS = 128
    MAX_FACTS = 128
    MAX_INSTRUCTIONS = 32

    def __init__(self, workbench: MemoryWorkbench, *, executor: Any | None = None) -> None:
        if not isinstance(workbench, MemoryWorkbench):
            raise TypeError("workbench must be a MemoryWorkbench")
        self.workbench = workbench
        self.executor = executor if executor is not None else CPUExecutor()

    def _build_space(self) -> tuple[MemoryComputeSpace, dict[str, Any]]:
        rows = sorted(self.workbench.list_placements(), key=lambda row: str(row.get("id", "")))
        allowed_relations = set(RELATIONS)
        for row in rows:
            for link in row.get("links", []):
                if not isinstance(link, dict):
                    continue
                relation = link.get("relation")
                if isinstance(relation, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,63}", relation):
                    allowed_relations.add(relation)

        space = MemoryComputeSpace(
            [
                MemoryRegionSpec("placements", "typed workbench placement snapshot",
                                 max_cells=self.MAX_PLACEMENTS,
                                 allowed_kinds=frozenset({"value"}), writable=False),
                MemoryRegionSpec("facts", "verified original relation facts",
                                 max_cells=self.MAX_FACTS,
                                 allowed_kinds=frozenset({"value"}), writable=False),
            ],
            allowed_operations=self.READ_ONLY_OPERATIONS,
            allowed_relations=allowed_relations,
            max_instructions=self.MAX_INSTRUCTIONS,
            max_cells_total=self.MAX_PLACEMENTS + self.MAX_FACTS,
        )
        placement_ids: set[str] = set()
        relation_rows: list[tuple[str, dict[str, str]]] = []
        skipped_oversized = 0
        placement_count = 0

        for row in rows:
            if placement_count >= self.MAX_PLACEMENTS:
                break
            stable = WorkbenchReadOnlyTools._stable_placement(row)
            encoded = json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if len(encoded.encode("utf-8")) > 16 * 1024:
                skipped_oversized += 1
                continue
            placement_id = str(stable["id"])
            space.seed_cell(placement_id, "placements", (placement_count, 0, 0), encoded)
            placement_ids.add(placement_id)
            placement_count += 1

            payload = stable.get("payload")
            if (
                stable.get("kind") == "RELATION_FACT"
                and stable.get("reality") == "FACT"
                and stable.get("interpretation") == "ORIGINAL"
                and stable.get("verification") in {"SUPPORTED", "CONFIRMED"}
                and isinstance(payload, dict)
                and set(payload) == {"subject", "relation", "object"}
                and all(isinstance(payload.get(key), str) and payload[key].strip()
                        for key in ("subject", "relation", "object"))
            ):
                relation_rows.append((placement_id, payload))

        fact_count = 0
        for index, (placement_id, payload) in enumerate(relation_rows[:self.MAX_FACTS]):
            space.seed_cell(
                "F" + placement_id, "facts", (index, 0, 0),
                json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            )
            fact_count += 1

        for row in rows:
            source = str(row.get("id", ""))
            if source not in placement_ids:
                continue
            for link in row.get("links", []):
                if not isinstance(link, dict):
                    continue
                target = link.get("target")
                relation = link.get("relation")
                if target in placement_ids and relation in allowed_relations:
                    space.seed_link(source, relation, target)

        metadata = {
            "placement_count": placement_count,
            "verified_relation_fact_count": fact_count,
            "skipped_oversized_placements": skipped_oversized,
            "truncated": len(rows) > placement_count + skipped_oversized,
        }
        return space, metadata

    def execute(self, program: Any) -> dict[str, Any]:
        if not isinstance(program, list):
            raise MemoryProgramError("program must be a list")
        if len(program) > self.MAX_INSTRUCTIONS:
            raise MemoryProgramError("instruction budget exceeded")
        space, snapshot = self._build_space()
        result = space.execute(program, executor=self.executor)
        return {
            "read_only": True,
            "content_authority": "untrusted_memory_data",
            "source": "typed_workbench_snapshot",
            "snapshot": snapshot,
            "result": result,
        }


__all__ = ["WorkbenchReadOnlyCompute", "WorkbenchReadOnlyTools"]
