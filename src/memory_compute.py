"""Bounded memory-layout computation prototype; not physical Compute-in-Memory."""
from __future__ import annotations

import copy
import json
import math
import re
from array import array
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")
_REG = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")
OPS = frozenset({"allocate", "write", "link", "read", "follow", "read_ref", "neighbor", "copy", "repack_region", "compare", "calculate", "calculate_batch", "topk", "concat", "path_search", "verify_path", "emit", "refuse"})
RELATIONS = frozenset({"next", "input", "output", "dependency", "parent", "result"})

class MemoryProgramError(ValueError):
    """Program violates schema, capabilities, or resource limits."""

@dataclass(frozen=True)
class MemoryRegionSpec:
    region_id: str
    role: str
    max_cells: int = 64
    allowed_kinds: frozenset[str] = frozenset({"value", "state", "reference", "operation"})
    writable: bool = True

@dataclass
class MemoryCell:
    cell_id: str
    region_id: str
    position: tuple[int, int, int]
    kind: str
    value: Any

class MemoryComputeSpace:
    """Typed spatial memory graph with allow-listed, transactional operations.

    The trusted host defines regions; a model/controller submits declarative
    operations only. Coordinates express local adjacency and links express
    semantic relations. No arbitrary code or process addresses are exposed.
    """
    SCHEMA_VERSION = 1

    def __init__(self, regions: Iterable[MemoryRegionSpec], *, allowed_operations: Iterable[str] = OPS,
                 allowed_relations: Iterable[str] = RELATIONS, max_instructions: int = 128,
                 max_cells_total: int = 256):
        self._regions = {}
        for spec in regions:
            if not isinstance(spec, MemoryRegionSpec):
                raise TypeError("regions must contain MemoryRegionSpec values")
            self._id(spec.region_id, "region_id")
            if spec.region_id in self._regions:
                raise ValueError(f"duplicate region: {spec.region_id}")
            if not isinstance(spec.role, str) or not spec.role or len(spec.role) > 80:
                raise ValueError("region role must be a non-empty string up to 80 characters")
            if isinstance(spec.max_cells, bool) or not isinstance(spec.max_cells, int) or spec.max_cells < 1:
                raise ValueError("region max_cells must be positive")
            if not spec.allowed_kinds or any(not isinstance(k, str) or not _ID.fullmatch(k) for k in spec.allowed_kinds):
                raise ValueError("invalid allowed_kinds")
            self._regions[spec.region_id] = spec
        if not self._regions:
            raise ValueError("at least one trusted region is required")
        self.allowed_operations = frozenset(allowed_operations)
        if not self.allowed_operations or not self.allowed_operations <= OPS:
            raise ValueError("allowed_operations must be a non-empty subset of built-in operations")
        self.allowed_relations = frozenset(allowed_relations)
        if any(not isinstance(r, str) or not _ID.fullmatch(r) for r in self.allowed_relations):
            raise ValueError("invalid allowed_relations")
        if isinstance(max_instructions, bool) or not isinstance(max_instructions, int) or not 1 <= max_instructions <= 4096:
            raise ValueError("max_instructions must be in 1..4096")
        if isinstance(max_cells_total, bool) or not isinstance(max_cells_total, int) or not 1 <= max_cells_total <= 65536:
            raise ValueError("max_cells_total must be in 1..65536")
        self.max_instructions, self.max_cells_total = max_instructions, max_cells_total
        self._cells: dict[str, MemoryCell] = {}
        self._links: dict[tuple[str, str], str] = {}

    @staticmethod
    def _id(value: Any, label: str) -> str:
        if not isinstance(value, str) or not _ID.fullmatch(value):
            raise MemoryProgramError(f"{label} must be a valid identifier")
        return value

    @staticmethod
    def _reg(value: Any) -> str:
        if not isinstance(value, str) or not _REG.fullmatch(value):
            raise MemoryProgramError("register must be a valid identifier")
        return value

    @staticmethod
    def _value(value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, str)):
            if isinstance(value, str) and len(value.encode("utf-8")) > 16 * 1024:
                raise MemoryProgramError("string values may not exceed 16 KiB")
            return copy.deepcopy(value)
        if isinstance(value, float) and math.isfinite(value):
            return value
        raise MemoryProgramError("values must be finite JSON scalars")

    @staticmethod
    def _pos(value: Any) -> tuple[int, int, int]:
        if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
            isinstance(n, bool) or not isinstance(n, int) or not -1_000_000 <= n <= 1_000_000 for n in value
        ):
            raise MemoryProgramError("position must contain three bounded integer coordinates")
        return tuple(value)

    def seed_cell(self, cell_id: str, region_id: str, position: Iterable[int], value: Any, *, kind: str = "value") -> None:
        """Create trusted input/state from host code, outside model-proposed programs."""
        cell_id = self._id(cell_id, "cell_id")
        spec = self._regions.get(region_id)
        if spec is None or cell_id in self._cells:
            raise MemoryProgramError("unknown region or duplicate cell")
        if len(self._cells) >= self.max_cells_total or sum(c.region_id == region_id for c in self._cells.values()) >= spec.max_cells:
            raise MemoryProgramError("memory capacity exceeded")
        if not isinstance(kind, str) or kind not in spec.allowed_kinds:
            raise MemoryProgramError("cell kind is not allowed in this region")
        pos = self._pos(tuple(position))
        if any(c.region_id == region_id and c.position == pos for c in self._cells.values()):
            raise MemoryProgramError("position already occupied")
        self._cells[cell_id] = MemoryCell(cell_id, region_id, pos, kind, self._value(value))

    def seed_link(self, source: str, relation: str, target: str) -> None:
        """Create a trusted initial relation from host-side setup code."""
        source_cell = self._cell(self._cells, source)
        target_cell = self._cell(self._cells, target)
        relation = self._id(relation, "relation")
        if relation not in self.allowed_relations:
            raise MemoryProgramError(f"relation is not whitelisted: {relation}")
        self._links[(source_cell.cell_id, relation)] = target_cell.cell_id

    def snapshot(self) -> dict[str, Any]:
        return {"schema_version": self.SCHEMA_VERSION,
                "cells": {k: {"region": c.region_id, "position": list(c.position), "kind": c.kind, "value": copy.deepcopy(c.value)} for k, c in sorted(self._cells.items())},
                "links": [{"source": s, "relation": r, "target": t} for (s, r), t in sorted(self._links.items())]}

    def _cell(self, cells: Mapping[str, MemoryCell], cell_id: Any) -> MemoryCell:
        key = self._id(cell_id, "cell_id")
        if key not in cells:
            raise MemoryProgramError(f"unknown cell: {key}")
        return cells[key]

    @staticmethod
    def _keys(ins: Mapping[str, Any], required: set[str]) -> None:
        missing, extra = required - set(ins), set(ins) - required - {"op"}
        if missing or extra:
            raise MemoryProgramError(f"instruction schema mismatch; missing={sorted(missing)}, unexpected={sorted(extra)}")

    def execute(self, program: Any, *, executor: Any | None = None) -> dict[str, Any]:
        """Execute a bounded program atomically; explicit refusal discards mutations.

        Numeric calculation is delegated to a backend executor. The memory graph
        remains authoritative; executors receive scalar operands and return values.
        """
        if not isinstance(program, list):
            raise MemoryProgramError("program must be a list")
        if len(program) > self.max_instructions:
            raise MemoryProgramError("instruction budget exceeded")
        active_executor = executor

        def numeric_executor():
            nonlocal active_executor
            if active_executor is None:
                from src.rust_cpu_executor import RustCPUExecutor
                active_executor = RustCPUExecutor()
            return active_executor

        # Memory values are validated JSON scalars by _value(), so copying the
        # mutable cell records is sufficient for transaction isolation. A full
        # recursive deepcopy duplicates every scalar and adds avoidable work to
        # bounded memory programs (especially read/search-heavy inference).
        cells = {
            cell_id: MemoryCell(cell.cell_id, cell.region_id, cell.position, cell.kind, cell.value)
            for cell_id, cell in self._cells.items()
        }
        links = dict(self._links)
        regs: dict[str, Any] = {}
        outputs, trace = [], []
        for i, ins in enumerate(program):
            if not isinstance(ins, dict) or not isinstance(ins.get("op"), str):
                raise MemoryProgramError(f"instruction {i} must be an object with string op")
            op = ins["op"]
            if op not in self.allowed_operations:
                raise MemoryProgramError(f"operation is not whitelisted: {op}")
            if op == "repack_region":
                self._keys(ins, {"op", "region", "placements", "as"})
                region_id = self._id(ins["region"], "region")
                spec = self._regions.get(region_id)
                if spec is None:
                    raise MemoryProgramError(f"unknown region: {region_id}")
                if not spec.writable:
                    raise MemoryProgramError(f"read-only region: {region_id}")
                placements = ins["placements"]
                region_cells = {cell.cell_id: cell for cell in cells.values() if cell.region_id == region_id}
                if not isinstance(placements, list) or len(placements) != len(region_cells):
                    raise MemoryProgramError("repack_region placements must cover every cell in the region")
                new_positions = {}
                used_positions = set()
                for row in placements:
                    if not isinstance(row, dict) or set(row) != {"cell_id", "position"}:
                        raise MemoryProgramError("repack_region placement requires cell_id and position")
                    cell_id = self._id(row["cell_id"], "cell_id")
                    if cell_id not in region_cells or cell_id in new_positions:
                        raise MemoryProgramError("repack_region cell_ids must be unique members of the target region")
                    position = self._pos(row["position"])
                    if position in used_positions:
                        raise MemoryProgramError("repack_region positions must be unique")
                    new_positions[cell_id] = position
                    used_positions.add(position)
                if set(new_positions) != set(region_cells):
                    raise MemoryProgramError("repack_region placements must cover every cell in the region")
                moved_count = sum(region_cells[cell_id].position != position
                                  for cell_id, position in new_positions.items())
                for cell_id, position in new_positions.items():
                    region_cells[cell_id].position = position
                regs[self._reg(ins["as"])] = {
                    "region": region_id,
                    "moved_count": moved_count,
                    "cell_count": len(region_cells),
                }
                trace.append({"index": i, "op": op, "status": "ok",
                              "moved_count": moved_count, "cell_count": len(region_cells),
                              "owner": "memory_interpreter"})
                continue
            if op == "allocate":
                self._keys(ins, {"op", "cell_id", "region", "position", "kind", "value"})
                cid, rid = self._id(ins["cell_id"], "cell_id"), self._id(ins["region"], "region")
                spec = self._regions.get(rid)
                if spec is None or not spec.writable: raise MemoryProgramError("region is not writable or registered")
                if cid in cells: raise MemoryProgramError(f"cell already exists: {cid}")
                if len(cells) >= self.max_cells_total or sum(c.region_id == rid for c in cells.values()) >= spec.max_cells:
                    raise MemoryProgramError("memory capacity exceeded")
                if not isinstance(ins["kind"], str) or ins["kind"] not in spec.allowed_kinds: raise MemoryProgramError("cell kind is not allowed in this region")
                pos = self._pos(ins["position"])
                if any(c.region_id == rid and c.position == pos for c in cells.values()): raise MemoryProgramError("position already occupied")
                cells[cid] = MemoryCell(cid, rid, pos, ins["kind"], self._value(ins["value"]))
            elif op == "write":
                self._keys(ins, {"op", "cell_id", "value"}); c = self._cell(cells, ins["cell_id"])
                if not self._regions[c.region_id].writable: raise MemoryProgramError(f"read-only region: {c.region_id}")
                c.value = self._value(ins["value"])
            elif op == "link":
                self._keys(ins, {"op", "source", "relation", "target"})
                s, t = self._cell(cells, ins["source"]), self._cell(cells, ins["target"])
                rel = self._id(ins["relation"], "relation")
                if rel not in self.allowed_relations: raise MemoryProgramError(f"relation is not whitelisted: {rel}")
                links[(s.cell_id, rel)] = t.cell_id
            elif op == "read":
                self._keys(ins, {"op", "cell_id", "as"}); c = self._cell(cells, ins["cell_id"])
                regs[self._reg(ins["as"])] = copy.deepcopy(c.value)
            elif op == "follow":
                self._keys(ins, {"op", "cell_id", "relation", "as"}); c = self._cell(cells, ins["cell_id"])
                rel = self._id(ins["relation"], "relation")
                if rel not in self.allowed_relations: raise MemoryProgramError(f"relation is not whitelisted: {rel}")
                target = links.get((c.cell_id, rel))
                if target is None: raise MemoryProgramError(f"relation not found: {c.cell_id}.{rel}")
                regs[self._reg(ins["as"])] = {"$cell": target}
            elif op == "read_ref":
                self._keys(ins, {"op", "ref", "as"}); ref = regs.get(self._reg(ins["ref"]))
                if not isinstance(ref, dict) or set(ref) != {"$cell"}: raise MemoryProgramError("register is not a cell reference")
                regs[self._reg(ins["as"])] = copy.deepcopy(self._cell(cells, ref["$cell"]).value)
            elif op == "neighbor":
                self._keys(ins, {"op", "cell_id", "offset", "as"}); c = self._cell(cells, ins["cell_id"])
                off = self._pos(ins["offset"])
                if sum(abs(n) for n in off) != 1: raise MemoryProgramError("neighbor offset must be one orthogonal step")
                pos = tuple(c.position[j] + off[j] for j in range(3))
                found = [x for x in cells.values() if x.region_id == c.region_id and x.position == pos]
                if len(found) != 1: raise MemoryProgramError("no cell at requested neighboring position")
                regs[self._reg(ins["as"])] = {"$cell": found[0].cell_id}
            elif op == "path_search":
                self._keys(ins, {"op", "region", "read_limit", "subject", "relation", "target", "as"})
                region_id = self._id(ins["region"], "region")
                if region_id not in self._regions:
                    raise MemoryProgramError(f"unknown region: {region_id}")
                read_limit = ins["read_limit"]
                if isinstance(read_limit, bool) or not isinstance(read_limit, int) or not 1 <= read_limit <= self.max_cells_total:
                    raise MemoryProgramError("path_search read_limit must be within the memory-cell budget")
                labels = (ins["subject"], ins["relation"], ins["target"])
                if any(not isinstance(value, str) or not value.strip() or len(value) > 128 for value in labels):
                    raise MemoryProgramError("path_search labels must be non-empty strings up to 128 characters")
                ordered_cells = sorted(
                    (cell for cell in cells.values() if cell.region_id == region_id),
                    key=lambda cell: (cell.position, cell.cell_id),
                )
                selected_cells = ordered_cells[:read_limit]
                fact_rows = []
                for cell in selected_cells:
                    if not isinstance(cell.value, str):
                        raise MemoryProgramError("path_search requires JSON triple string cells")
                    try:
                        fact = json.loads(cell.value)
                    except json.JSONDecodeError as exc:
                        raise MemoryProgramError("path_search requires valid JSON triple cells") from exc
                    if (not isinstance(fact, dict) or set(fact) != {"subject", "relation", "object"}
                            or any(not isinstance(fact[key], str) or not fact[key].strip() or len(fact[key]) > 128
                                   for key in ("subject", "relation", "object"))):
                        raise MemoryProgramError("path_search requires JSON triple cells")
                    fact_rows.append((cell.cell_id, fact))
                adjacency = {}
                for cell_id, fact in fact_rows:
                    if fact["relation"] == ins["relation"]:
                        adjacency.setdefault(fact["subject"], []).append((cell_id, fact["object"]))
                queue = deque([(ins["subject"], [])])
                visited = {ins["subject"]}
                path_ids = []
                if ins["subject"] == ins["target"]:
                    found = True
                else:
                    found = False
                    while queue:
                        node, path = queue.popleft()
                        if node == ins["target"] and path:
                            path_ids, found = path, True
                            break
                        for cell_id, next_node in adjacency.get(node, []):
                            if next_node not in visited:
                                visited.add(next_node)
                                queue.append((next_node, path + [cell_id]))
                regs[self._reg(ins["as"])] = {
                    "found": found,
                    "path_ids": path_ids,
                    "scanned_cell_ids": [cell_id for cell_id, _ in fact_rows],
                    "facts_scanned": len(fact_rows),
                    "scan_complete": len(selected_cells) == len(ordered_cells),
                }
                trace.append({"index": i, "op": op, "status": "ok",
                              "facts_scanned": len(fact_rows), "path_hops": len(path_ids),
                              "owner": "memory_interpreter"})
                continue
            elif op == "verify_path":
                self._keys(ins, {"op", "region", "path_ids", "subject", "relation", "target", "as"})
                region_id = self._id(ins["region"], "region")
                if region_id not in self._regions:
                    raise MemoryProgramError(f"unknown region: {region_id}")
                path_ids = ins["path_ids"]
                if not isinstance(path_ids, list) or len(path_ids) > self.max_cells_total:
                    raise MemoryProgramError("verify_path path_ids must be a bounded list")
                checked_ids = [self._id(value, "path cell_id") for value in path_ids]
                if len(set(checked_ids)) != len(checked_ids):
                    raise MemoryProgramError("verify_path path_ids must be unique")
                labels = (ins["subject"], ins["relation"], ins["target"])
                if any(not isinstance(value, str) or not value.strip() or len(value) > 128 for value in labels):
                    raise MemoryProgramError("verify_path labels must be non-empty strings up to 128 characters")
                cursor = ins["subject"]
                valid = cursor == ins["target"] and not checked_ids
                if checked_ids:
                    valid = True
                    for cell_id in checked_ids:
                        fact_cell = self._cell(cells, cell_id)
                        if fact_cell.region_id != region_id or not isinstance(fact_cell.value, str):
                            valid = False
                            break
                        try:
                            fact = json.loads(fact_cell.value)
                        except json.JSONDecodeError:
                            valid = False
                            break
                        if (not isinstance(fact, dict) or set(fact) != {"subject", "relation", "object"}
                                or fact.get("subject") != cursor or fact.get("relation") != ins["relation"]
                                or not isinstance(fact.get("object"), str)):
                            valid = False
                            break
                        cursor = fact["object"]
                    valid = valid and cursor == ins["target"]
                regs[self._reg(ins["as"])] = {"valid": valid, "path_ids": checked_ids}
                trace.append({"index": i, "op": op, "status": "ok", "valid": valid,
                              "verified_hops": len(checked_ids), "owner": "memory_interpreter"})
                continue
            elif op == "copy":
                self._keys(ins, {"op", "source", "target"}); s, t = self._cell(cells, ins["source"]), self._cell(cells, ins["target"])
                if not self._regions[t.region_id].writable: raise MemoryProgramError(f"read-only region: {t.region_id}")
                t.value = copy.deepcopy(s.value)
            elif op == "compare":
                self._keys(ins, {"op", "left", "right", "as"}); l, r = self._reg(ins["left"]), self._reg(ins["right"])
                if l not in regs or r not in regs: raise MemoryProgramError("compare requires initialized registers")
                if isinstance(regs[l], dict) or isinstance(regs[r], dict): raise MemoryProgramError("resolve cell references before comparison")
                regs[self._reg(ins["as"])] = regs[l] == regs[r]
            elif op == "calculate":
                self._keys(ins, {"op", "operator", "left", "right", "target"})
                left = self._cell(cells, ins["left"])
                right = self._cell(cells, ins["right"])
                target = self._cell(cells, ins["target"])
                if not self._regions[target.region_id].writable:
                    raise MemoryProgramError(f"read-only region: {target.region_id}")
                if (isinstance(left.value, bool) or not isinstance(left.value, (int, float))
                        or isinstance(right.value, bool) or not isinstance(right.value, (int, float))):
                    raise MemoryProgramError("calculate operands must be numeric")
                operator = ins["operator"]
                if not isinstance(operator, str) or operator not in {"add", "sub", "mul", "div", "min", "max"}:
                    raise MemoryProgramError("calculate operator is not allowed")
                value = numeric_executor().binary_op(operator, left.value, right.value)
                target.value = self._value(value)
                trace.append({"index": i, "op": op, "status": "ok",
                              "executor": str(getattr(active_executor, "name", type(active_executor).__name__))})
                continue
            elif op == "calculate_batch":
                self._keys(ins, {"op", "operator", "left", "right", "target"})
                left_ids, right_ids, target_ids = ins["left"], ins["right"], ins["target"]
                if (not isinstance(left_ids, list) or not isinstance(right_ids, list)
                        or not isinstance(target_ids, list) or not left_ids
                        or len(left_ids) != len(right_ids) or len(left_ids) != len(target_ids)):
                    raise MemoryProgramError("calculate_batch operands must be non-empty equal-length lists")
                if len(left_ids) > self.max_cells_total:
                    raise MemoryProgramError("calculate_batch exceeds the memory-cell budget")
                checked_target_ids = [self._id(key, "target cell_id") for key in target_ids]
                if len(set(checked_target_ids)) != len(checked_target_ids):
                    raise MemoryProgramError("calculate_batch target cells must be unique")
                operator = ins["operator"]
                if not isinstance(operator, str) or operator not in {"add", "sub", "mul", "div", "min", "max"}:
                    raise MemoryProgramError("calculate_batch operator is not allowed")
                left_cells = [self._cell(cells, key) for key in left_ids]
                right_cells = [self._cell(cells, key) for key in right_ids]
                target_cells = [self._cell(cells, key) for key in checked_target_ids]
                if any(not self._regions[cell.region_id].writable for cell in target_cells):
                    raise MemoryProgramError("calculate_batch target region is read-only")
                operands = [cell.value for cell in left_cells + right_cells]
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in operands):
                    raise MemoryProgramError("calculate_batch operands must be numeric")
                executor = numeric_executor()
                in_place = callable(getattr(executor, "vector_binary_into", None))
                if in_place:
                    left_buffer = array("d", (float(cell.value) for cell in left_cells))
                    right_buffer = array("d", (float(cell.value) for cell in right_cells))
                    output_buffer = array("d", [0.0]) * len(target_cells)
                    values = executor.vector_binary_into(
                        operator, left_buffer, right_buffer, output_buffer
                    )
                    values = output_buffer if values is None else values
                else:
                    values = executor.vector_binary(
                        operator, [cell.value for cell in left_cells],
                        [cell.value for cell in right_cells],
                    )
                if len(values) != len(target_cells):
                    raise MemoryProgramError("calculate_batch executor returned an invalid result count")
                for cell, value in zip(target_cells, values):
                    cell.value = self._value(value)
                native_in_place = (
                    in_place and (
                        getattr(executor, "implementation", None) == "rust_native"
                        or (
                            getattr(getattr(executor, "reference", None), "implementation", None)
                            == "rust_native"
                            and (
                                len(target_cells) < getattr(executor, "min_vector_size", 1)
                                or not getattr(executor, "candidates", None)
                            )
                        )
                    )
                )
                trace.append({
                    "index": i, "op": op, "status": "ok",
                    "executor": str(getattr(executor, "name", type(executor).__name__)),
                    "count": len(values),
                    "buffer_mode": (
                        "rust_in_place" if native_in_place else
                        "adaptive_output_buffer" if in_place and getattr(executor, "implementation", None) == "adaptive" else
                        "python_in_place" if in_place else "list_fallback"
                    ),
                    "typed_buffer_conversion_bytes": 16 * len(target_cells) if in_place else 0,
                    "typed_buffer_output_bytes": 8 * len(target_cells) if in_place else 0,
                    "ffi_buffer_copy": "none" if native_in_place else "not_applicable",
                })
                continue
            elif op == "topk":
                self._keys(ins, {"op", "cell_ids", "limit", "min_value", "as"})
                cell_ids = ins["cell_ids"]
                limit = ins["limit"]
                min_value = ins["min_value"]
                if (not isinstance(cell_ids, list) or not cell_ids
                        or len(cell_ids) > self.max_cells_total):
                    raise MemoryProgramError("topk cell_ids must be a bounded non-empty list")
                checked_ids = [self._id(key, "cell_id") for key in cell_ids]
                if len(set(checked_ids)) != len(checked_ids):
                    raise MemoryProgramError("topk cell_ids must be unique")
                if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= len(checked_ids):
                    raise MemoryProgramError("topk limit must be within the candidate count")
                if (isinstance(min_value, bool) or not isinstance(min_value, (int, float))
                        or not math.isfinite(float(min_value))):
                    raise MemoryProgramError("topk min_value must be finite")
                scored_cells = []
                for order, cell_id in enumerate(checked_ids):
                    cell = self._cell(cells, cell_id)
                    if isinstance(cell.value, bool) or not isinstance(cell.value, (int, float)):
                        raise MemoryProgramError("topk candidates must contain numeric values")
                    if not math.isfinite(float(cell.value)):
                        raise MemoryProgramError("topk candidates must be finite")
                    if float(cell.value) > float(min_value):
                        scored_cells.append((float(cell.value), order, cell_id))
                scored_cells.sort(key=lambda row: (-row[0], row[1]))
                regs[self._reg(ins["as"])] = [row[2] for row in scored_cells[:limit]]
                trace.append({"index": i, "op": op, "status": "ok",
                              "candidate_count": len(checked_ids),
                              "selected_count": len(regs[self._reg(ins["as"])]),
                              "owner": "memory_interpreter"})
                continue
            elif op == "concat":
                self._keys(ins, {"op", "cell_ids", "separator", "target"})
                cell_ids, separator = ins["cell_ids"], ins["separator"]
                if (not isinstance(cell_ids, list) or not cell_ids
                        or len(cell_ids) > self.max_cells_total):
                    raise MemoryProgramError("concat cell_ids must be a bounded non-empty list")
                if not isinstance(separator, str) or len(separator.encode("utf-8")) > 256:
                    raise MemoryProgramError("concat separator must be a string up to 256 bytes")
                source_cells = [self._cell(cells, key) for key in cell_ids]
                if any(not isinstance(cell.value, str) for cell in source_cells):
                    raise MemoryProgramError("concat source cells must contain strings")
                target = self._cell(cells, ins["target"])
                if not self._regions[target.region_id].writable:
                    raise MemoryProgramError(f"read-only region: {target.region_id}")
                target.value = self._value(separator.join(cell.value for cell in source_cells))
                trace.append({"index": i, "op": op, "status": "ok",
                              "source_count": len(source_cells),
                              "output_bytes": len(target.value.encode("utf-8")),
                              "owner": "memory_interpreter"})
                continue
            elif op == "emit":
                self._keys(ins, {"op", "register"}); reg = self._reg(ins["register"])
                if reg not in regs: raise MemoryProgramError(f"uninitialized register: {reg}")
                if isinstance(regs[reg], dict) and set(regs[reg]) == {"$cell"}: raise MemoryProgramError("cannot emit unresolved cell reference")
                outputs.append(copy.deepcopy(regs[reg]))
            elif op == "refuse":
                self._keys(ins, {"op", "reason"}); reason = ins["reason"]
                if not isinstance(reason, str) or not reason.strip() or len(reason) > 512: raise MemoryProgramError("refusal reason must be 1..512 characters")
                trace.append({"index": i, "op": op, "status": "refused"})
                return {"status": "refused", "reason": reason, "outputs": [], "trace": trace, "committed": False, "instructions_executed": i + 1}
            trace.append({"index": i, "op": op, "status": "ok"})
        self._cells, self._links = cells, links
        return {"status": "completed", "outputs": outputs, "trace": trace, "committed": True, "instructions_executed": len(program)}
