"""Unified scene graph for text, vector geometry, layered illustration and animation.

The graph is a language-independent interchange model, not a trained generator.
Schema v2 adds explicit illustration layers, palettes, contours and semantic regions;
legacy v1 TEXT/PATH2D/MESH3D/ANIMATION records remain loadable.
"""
from __future__ import annotations

import copy
import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any


class SceneGraph:
    SCHEMA_VERSION = 2
    LEGACY_SCHEMA_VERSION = 1
    MAX_NODES = 10000
    MAX_VERTICES = 1_000_000
    NODE_TYPES = frozenset({
        "TEXT", "PATH2D", "MESH3D", "ANIMATION",
        "LAYER", "PALETTE", "CONTOUR", "REGION",
    })
    LEGACY_NODE_TYPES = frozenset({"TEXT", "PATH2D", "MESH3D", "ANIMATION"})
    LAYER_ROLES = frozenset({"background", "line", "flat", "shadow", "highlight", "foreground", "content"})
    REGION_KINDS = frozenset({"background", "object", "part", "shadow", "highlight", "unknown"})
    _COLOR = re.compile(r"^#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?$")

    def __init__(self) -> None:
        self._nodes: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _finite(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
        return float(value)

    @staticmethod
    def _json_value(value: Any, name: str) -> Any:
        try:
            return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be finite JSON-compatible data") from exc

    @classmethod
    def _color(cls, value: Any, name: str = "color") -> str:
        if not isinstance(value, str) or not cls._COLOR.fullmatch(value):
            raise ValueError(f"{name} must be #RRGGBB or #RRGGBBAA")
        return value.lower()

    @staticmethod
    def _normalize_path_commands(commands: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if not isinstance(commands, (list, tuple)) or not commands:
            raise ValueError("2D path commands must be a non-empty sequence")
        normalized: list[dict[str, Any]] = []
        coordinate_counts = {"M": 2, "L": 2, "Q": 4, "C": 6, "Z": 0}
        for command in commands:
            if not isinstance(command, Mapping) or not isinstance(command.get("op"), str):
                raise TypeError("each path command must include an operation")
            operation = command["op"].upper()
            if operation not in coordinate_counts:
                raise ValueError(f"unsupported path operation: {operation}")
            expected = coordinate_counts[operation]
            keys = ("x", "y", "x1", "y1", "x2", "y2")[:expected]
            normalized.append({"op": operation, **{
                key: SceneGraph._finite(command.get(key), f"path.{key}") for key in keys
            }})
        return normalized

    def _add(self, node_id: str, node_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(node_id, str) or not node_id or len(node_id) > 128:
            raise ValueError("node id must be a non-empty string up to 128 characters")
        if node_id in self._nodes:
            raise ValueError(f"duplicate scene node id: {node_id}")
        if len(self._nodes) >= self.MAX_NODES:
            raise ValueError("scene graph node limit exceeded")
        node = {"id": node_id, "type": node_type, "payload": self._json_value(dict(payload), "node payload")}
        self._nodes[node_id] = node
        return copy.deepcopy(node)

    def add_layer(
        self, node_id: str, *, name: str, role: str = "content", z_index: int = 0,
        visible: bool = True, opacity: float = 1.0,
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise ValueError("layer name must be non-empty text up to 128 characters")
        if not isinstance(role, str) or role not in self.LAYER_ROLES:
            raise ValueError(f"unsupported layer role: {role}")
        if isinstance(z_index, bool) or not isinstance(z_index, int) or not -100000 <= z_index <= 100000:
            raise ValueError("layer z_index must be an integer in [-100000, 100000]")
        if not isinstance(visible, bool):
            raise TypeError("layer visible must be boolean")
        opacity_value = self._finite(opacity, "layer opacity")
        if not 0.0 <= opacity_value <= 1.0:
            raise ValueError("layer opacity must be in [0, 1]")
        return self._add(node_id, "LAYER", {
            "name": name.strip(), "role": role, "z_index": z_index,
            "visible": visible, "opacity": opacity_value,
        })

    def add_palette(self, node_id: str, colors: Mapping[str, str]) -> dict[str, Any]:
        if not isinstance(colors, Mapping) or not colors or len(colors) > 512:
            raise ValueError("palette colors must be a non-empty mapping of at most 512 entries")
        normalized: dict[str, str] = {}
        for color_id, color in colors.items():
            if not isinstance(color_id, str) or not color_id.strip() or len(color_id) > 64:
                raise ValueError("palette color IDs must be non-empty strings up to 64 characters")
            normalized[color_id] = self._color(color, f"palette color {color_id}")
        return self._add(node_id, "PALETTE", {"colors": normalized})

    def add_contour(
        self, node_id: str, commands: Sequence[Mapping[str, Any]], *, layer_id: str,
        closed: bool = True, stroke_color: str = "#000000", stroke_width: float = 1.0,
    ) -> dict[str, Any]:
        layer = self._nodes.get(layer_id) if isinstance(layer_id, str) else None
        if layer is None or layer.get("type") != "LAYER":
            raise ValueError("contour layer_id must reference an existing LAYER node")
        if not isinstance(closed, bool):
            raise TypeError("contour closed must be boolean")
        normalized = self._normalize_path_commands(commands)
        has_close = normalized[-1]["op"] == "Z"
        if normalized[0]["op"] != "M":
            raise ValueError("contours must begin with M")
        if closed != has_close:
            raise ValueError("closed contours must end with Z; open contours must not")
        if any(command["op"] == "Z" for command in normalized[:-1]):
            raise ValueError("Z may only appear as the final contour command")
        width = self._finite(stroke_width, "stroke_width")
        if width <= 0:
            raise ValueError("stroke_width must be positive")
        return self._add(node_id, "CONTOUR", {
            "commands": normalized, "layer_id": layer_id, "closed": closed,
            "stroke_color": self._color(stroke_color, "stroke_color"), "stroke_width": width,
        })

    def add_region(
        self, node_id: str, *, contour_id: str, palette_id: str, color_id: str,
        layer_id: str | None = None, region_kind: str = "object",
        adjacent_to: Sequence[str] = (), contained_by: str | None = None,
    ) -> dict[str, Any]:
        contour = self._nodes.get(contour_id)
        if (contour is None or contour.get("type") != "CONTOUR"
                or not contour.get("payload", {}).get("closed", False)):
            raise ValueError("region contour_id must reference an existing closed CONTOUR node")
        palette = self._nodes.get(palette_id)
        if palette is None or palette.get("type") != "PALETTE":
            raise ValueError("region palette_id must reference an existing PALETTE node")
        if not isinstance(color_id, str) or color_id not in palette["payload"]["colors"]:
            raise ValueError("region color_id must exist in the referenced palette")
        resolved_layer = layer_id or contour["payload"]["layer_id"]
        layer = self._nodes.get(resolved_layer)
        if layer is None or layer.get("type") != "LAYER":
            raise ValueError("region layer_id must reference an existing LAYER node")
        if not isinstance(region_kind, str) or region_kind not in self.REGION_KINDS:
            raise ValueError(f"unsupported region kind: {region_kind}")
        if not isinstance(adjacent_to, (list, tuple)) or len(adjacent_to) > 256:
            raise ValueError("adjacent_to must be a bounded sequence of region IDs")
        if any(not isinstance(item, str) or not item or item == node_id for item in adjacent_to):
            raise ValueError("adjacent_to must contain other non-empty region IDs")
        if len(set(adjacent_to)) != len(adjacent_to):
            raise ValueError("adjacent_to cannot contain duplicate IDs")
        if contained_by is not None and (not isinstance(contained_by, str) or not contained_by or contained_by == node_id):
            raise ValueError("contained_by must be another region ID or None")
        return self._add(node_id, "REGION", {
            "contour_id": contour_id, "palette_id": palette_id, "color_id": color_id,
            "layer_id": resolved_layer, "region_kind": region_kind,
            "adjacent_to": list(adjacent_to), "contained_by": contained_by,
        })

    def add_text(
        self, node_id: str, text: str, *, transform: Mapping[str, Any] | None = None,
        style: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(text, str):
            raise TypeError("text node content must be a string")
        transform_data = dict(transform or {})
        for key, value in transform_data.items():
            self._finite(value, f"transform.{key}")
        return self._add(node_id, "TEXT", {"text": text, "transform": transform_data, "style": dict(style or {})})

    def add_path2d(
        self, node_id: str, commands: Sequence[Mapping[str, Any]], *,
        transform: Mapping[str, Any] | None = None, style: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized = self._normalize_path_commands(commands)
        transform_data = dict(transform or {})
        for key, value in transform_data.items():
            self._finite(value, f"transform.{key}")
        return self._add(node_id, "PATH2D", {
            "commands": normalized, "transform": transform_data, "style": dict(style or {}),
        })

    def add_mesh3d(
        self, node_id: str, *, vertices: Sequence[Sequence[float]], indices: Sequence[int],
        normals: Sequence[Sequence[float]] | None = None, attributes: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(vertices, (list, tuple)) or not vertices or len(vertices) > self.MAX_VERTICES:
            raise ValueError("mesh vertices must be a non-empty bounded sequence")
        normalized_vertices = []
        for vertex in vertices:
            if not isinstance(vertex, (list, tuple)) or len(vertex) != 3:
                raise ValueError("each mesh vertex must contain exactly three coordinates")
            normalized_vertices.append([self._finite(value, "vertex coordinate") for value in vertex])
        if not isinstance(indices, (list, tuple)) or not indices or len(indices) % 3:
            raise ValueError("mesh indices must define complete triangles")
        normalized_indices = []
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(vertices):
                raise ValueError("mesh index is outside the vertex array")
            normalized_indices.append(index)
        normalized_normals = None
        if normals is not None:
            if len(normals) != len(vertices):
                raise ValueError("mesh normals must match the vertex count")
            normalized_normals = []
            for normal in normals:
                if not isinstance(normal, (list, tuple)) or len(normal) != 3:
                    raise ValueError("each mesh normal must contain three components")
                normalized_normals.append([self._finite(value, "normal component") for value in normal])
        return self._add(node_id, "MESH3D", {
            "vertices": normalized_vertices, "indices": normalized_indices,
            "normals": normalized_normals, "attributes": dict(attributes or {}),
        })

    def add_animation(
        self, node_id: str, *, target: str, property_path: str,
        keyframes: Sequence[Mapping[str, Any]], interpolation: str = "LINEAR",
    ) -> dict[str, Any]:
        if target not in self._nodes:
            raise KeyError(f"animation target does not exist: {target}")
        if not isinstance(property_path, str) or not property_path or len(property_path) > 256:
            raise ValueError("property_path must be a bounded non-empty string")
        if interpolation not in {"LINEAR", "STEP", "CUBIC"}:
            raise ValueError("unsupported animation interpolation")
        if not isinstance(keyframes, (list, tuple)) or len(keyframes) < 2:
            raise ValueError("animation requires at least two keyframes")
        frames = []
        previous_time = -math.inf
        for frame in keyframes:
            if not isinstance(frame, Mapping) or "time" not in frame or "value" not in frame:
                raise ValueError("keyframes require time and value")
            moment = self._finite(frame["time"], "keyframe time")
            if moment < 0 or moment <= previous_time:
                raise ValueError("animation keyframe times must be non-negative and strictly increasing")
            frames.append({"time": moment, "value": self._json_value(frame["value"], "keyframe value")})
            previous_time = moment
        return self._add(node_id, "ANIMATION", {
            "target": target, "property_path": property_path,
            "interpolation": interpolation, "keyframes": frames,
        })

    @classmethod
    def from_dict(cls, snapshot: Mapping[str, Any]) -> SceneGraph:
        if not isinstance(snapshot, Mapping):
            raise TypeError("scene snapshot must be a mapping")
        version = snapshot.get("schema_version")
        if (isinstance(version, bool) or not isinstance(version, int)
                or version not in {cls.LEGACY_SCHEMA_VERSION, cls.SCHEMA_VERSION}):
            raise ValueError("unsupported scene graph schema version")
        records = snapshot.get("nodes")
        if not isinstance(records, list) or len(records) > cls.MAX_NODES:
            raise ValueError("scene snapshot nodes must be a bounded list")
        scene = cls()
        allowed_types = cls.LEGACY_NODE_TYPES if version == cls.LEGACY_SCHEMA_VERSION else cls.NODE_TYPES
        for record in records:
            if not isinstance(record, Mapping) or set(record) != {"id", "type", "payload"}:
                raise ValueError("scene node record must contain id, type and payload only")
            node_id, node_type, payload = record["id"], record["type"], record["payload"]
            if not isinstance(node_type, str) or node_type not in allowed_types or not isinstance(payload, Mapping):
                raise ValueError("scene node type or payload is invalid for its schema")
            scene._add(node_id, node_type, payload)
        validation = scene.validate()
        if validation["status"] != "valid":
            raise ValueError("invalid scene graph snapshot: " + "; ".join(validation["errors"]))
        return scene

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.SCHEMA_VERSION, "nodes": copy.deepcopy(list(self._nodes.values()))}

    def validate(self) -> dict[str, Any]:
        errors: list[str] = []
        regions: dict[str, dict[str, Any]] = {}
        for node_id, node in self._nodes.items():
            if node.get("id") != node_id or node.get("type") not in self.NODE_TYPES:
                errors.append(f"invalid node identity/type: {node_id}")
                continue
            payload = node.get("payload", {})
            kind = node["type"]
            if not isinstance(payload, dict):
                errors.append(f"invalid node payload: {node_id}")
                continue
            if kind == "ANIMATION" and payload.get("target") not in self._nodes:
                errors.append(f"animation target missing: {node_id}")
            elif kind == "MESH3D":
                vertices, indices = payload.get("vertices", []), payload.get("indices", [])
                if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= len(vertices) for index in indices):
                    errors.append(f"mesh indices invalid: {node_id}")
            elif kind == "LAYER":
                if (not isinstance(payload.get("name"), str) or payload.get("role") not in self.LAYER_ROLES
                        or isinstance(payload.get("z_index"), bool) or not isinstance(payload.get("z_index"), int)
                        or not -100000 <= payload.get("z_index", 100001) <= 100000
                        or not isinstance(payload.get("visible"), bool)
                        or not isinstance(payload.get("opacity"), (int, float))
                        or not math.isfinite(float(payload.get("opacity", math.nan)))
                        or not 0 <= float(payload.get("opacity", -1)) <= 1):
                    errors.append(f"layer payload invalid: {node_id}")
            elif kind == "PALETTE":
                colors = payload.get("colors")
                if not isinstance(colors, dict) or not colors:
                    errors.append(f"palette colors invalid: {node_id}")
                elif any(not isinstance(key, str) or not key or not isinstance(value, str) or not self._COLOR.fullmatch(value) for key, value in colors.items()):
                    errors.append(f"palette color invalid: {node_id}")
            elif kind == "CONTOUR":
                layer = self._nodes.get(payload.get("layer_id"))
                commands = payload.get("commands")
                if layer is None or layer.get("type") != "LAYER":
                    errors.append(f"contour layer missing: {node_id}")
                try:
                    normalized = self._normalize_path_commands(commands)
                    closed = payload.get("closed")
                    if not isinstance(closed, bool) or (normalized[-1]["op"] == "Z") != closed:
                        errors.append(f"contour closure invalid: {node_id}")
                    if any(command["op"] == "Z" for command in normalized[:-1]):
                        errors.append(f"contour close command position invalid: {node_id}")
                    self._color(payload.get("stroke_color"), "stroke_color")
                    if self._finite(payload.get("stroke_width"), "stroke_width") <= 0:
                        errors.append(f"contour stroke width invalid: {node_id}")
                except (TypeError, ValueError):
                    errors.append(f"contour geometry invalid: {node_id}")
            elif kind == "REGION":
                regions[node_id] = payload
                contour = self._nodes.get(payload.get("contour_id"))
                palette = self._nodes.get(payload.get("palette_id"))
                layer = self._nodes.get(payload.get("layer_id"))
                if (contour is None or contour.get("type") != "CONTOUR"
                        or not contour.get("payload", {}).get("closed", False)):
                    errors.append(f"region closed contour missing: {node_id}")
                color_id = payload.get("color_id")
                if (palette is None or palette.get("type") != "PALETTE"
                        or not isinstance(color_id, str)
                        or color_id not in (palette or {}).get("payload", {}).get("colors", {})):
                    errors.append(f"region palette/color missing: {node_id}")
                if layer is None or layer.get("type") != "LAYER":
                    errors.append(f"region layer missing: {node_id}")
                if payload.get("region_kind") not in self.REGION_KINDS:
                    errors.append(f"region kind invalid: {node_id}")
                adjacent = payload.get("adjacent_to", [])
                if (not isinstance(adjacent, list)
                        or any(not isinstance(item, str) or not item or item == node_id for item in adjacent)
                        or len(set(adjacent)) != len(adjacent)):
                    errors.append(f"region adjacency invalid: {node_id}")
                if payload.get("contained_by") == node_id:
                    errors.append(f"region cannot contain itself: {node_id}")
        for node_id, payload in regions.items():
            for adjacent_id in payload.get("adjacent_to", []):
                if not isinstance(adjacent_id, str) or adjacent_id not in regions:
                    errors.append(f"region adjacency target missing: {node_id}->{adjacent_id}")
            parent = payload.get("contained_by")
            if parent is not None and (not isinstance(parent, str) or parent not in regions):
                errors.append(f"region containment target missing: {node_id}->{parent}")
        colors: dict[str, int] = {}

        def visit_region(region_id: str) -> None:
            state = colors.get(region_id, 0)
            if state == 1:
                errors.append(f"region containment cycle: {region_id}")
                return
            if state == 2:
                return
            colors[region_id] = 1
            parent = regions[region_id].get("contained_by")
            if parent in regions:
                visit_region(parent)
            colors[region_id] = 2

        for region_id in regions:
            visit_region(region_id)
        return {"status": "valid" if not errors else "invalid", "node_count": len(self._nodes), "errors": errors}

    @staticmethod
    def _svg_transform(transform: Mapping[str, Any]) -> str:
        x, y = transform.get("x", 0), transform.get("y", 0)
        scale = transform.get("scale", 1)
        rotate = transform.get("rotate", 0)
        pieces = []
        if x or y:
            pieces.append(f"translate({x} {y})")
        if rotate:
            pieces.append(f"rotate({rotate})")
        if scale != 1:
            pieces.append(f"scale({scale})")
        return " ".join(pieces)

    @staticmethod
    def _svg_style(style: Mapping[str, Any]) -> str:
        allowed = {"fill", "stroke", "stroke-width", "opacity", "font-size", "font-family"}
        pairs = []
        for key, value in style.items():
            if key not in allowed or not isinstance(value, (str, int, float)):
                continue
            rendered = str(value)
            if any(char in rendered for char in "<>\"'"):
                continue
            pairs.append(f"{key}:{rendered}")
        return ";".join(pairs)

    @staticmethod
    def _path_data(commands: Sequence[Mapping[str, Any]]) -> str:
        path_parts = []
        for command in commands:
            operation = command["op"]
            values = [command[key] for key in ("x", "y", "x1", "y1", "x2", "y2") if key in command]
            path_parts.append(operation + (" " + " ".join(str(value) for value in values) if values else ""))
        return " ".join(path_parts)

    def _layer_for(self, node: Mapping[str, Any]) -> Mapping[str, Any] | None:
        payload = node["payload"]
        layer_id = payload.get("layer_id")
        if node["type"] == "REGION" and not layer_id:
            contour = self._nodes.get(payload.get("contour_id"))
            layer_id = contour["payload"].get("layer_id") if contour else None
        layer = self._nodes.get(layer_id) if layer_id else None
        return layer if layer and layer["type"] == "LAYER" else None

    def export_svg(self) -> str:
        validation = self.validate()
        if validation["status"] != "valid":
            raise ValueError("cannot export an invalid scene graph")
        drawable_types = {"TEXT", "PATH2D", "CONTOUR", "REGION"}
        indexed = [(index, node) for index, node in enumerate(self._nodes.values()) if node["type"] in drawable_types]
        type_order = {"REGION": 0, "PATH2D": 1, "CONTOUR": 2, "TEXT": 3}
        indexed.sort(key=lambda item: (
            int((self._layer_for(item[1]) or {}).get("payload", {}).get("z_index", 0)),
            type_order[item[1]["type"]], item[0],
        ))
        fragments = []
        for _, node in indexed:
            kind, payload = node["type"], node["payload"]
            layer = self._layer_for(node)
            layer_payload = layer["payload"] if layer else {}
            if layer_payload and not layer_payload.get("visible", True):
                continue
            opacity = float(layer_payload.get("opacity", 1.0))
            opacity_attr = f' opacity="{opacity:g}"' if opacity < 1 else ""
            if kind == "TEXT":
                transform = self._svg_transform(payload.get("transform", {}))
                style = self._svg_style(payload.get("style", {}))
                transform_attr = f' transform="{html.escape(transform, quote=True)}"' if transform else ""
                style_attr = f' style="{html.escape(style, quote=True)}"' if style else ""
                fragments.append(f'<text{transform_attr}{style_attr}{opacity_attr}>{html.escape(payload["text"])}</text>')
            elif kind == "PATH2D":
                transform = self._svg_transform(payload.get("transform", {}))
                style = self._svg_style(payload.get("style", {}))
                transform_attr = f' transform="{html.escape(transform, quote=True)}"' if transform else ""
                style_attr = f' style="{html.escape(style, quote=True)}"' if style else ""
                fragments.append(f'<path d="{self._path_data(payload["commands"])}"{transform_attr}{style_attr}{opacity_attr}/>')
            elif kind == "CONTOUR":
                path_data = self._path_data(payload["commands"])
                stroke = self._color(payload["stroke_color"])
                width = float(payload["stroke_width"])
                fragments.append(f'<path d="{path_data}" fill="none" stroke="{stroke}" stroke-width="{width:g}"{opacity_attr}/>')
            elif kind == "REGION":
                contour = self._nodes[payload["contour_id"]]["payload"]
                palette = self._nodes[payload["palette_id"]]["payload"]["colors"]
                fill = self._color(palette[payload["color_id"]])
                fragments.append(f'<path d="{self._path_data(contour["commands"])}" fill="{fill}" stroke="none"{opacity_attr}/>')
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">' + "".join(fragments) + "</svg>"

    def export_data(self) -> dict[str, Any]:
        svg_types = {"TEXT", "PATH2D", "CONTOUR", "REGION"}
        svg_ids = [node["id"] for node in self._nodes.values() if node["type"] in svg_types]
        non_svg_ids = [node["id"] for node in self._nodes.values() if node["type"] not in svg_types]
        return {
            "schema_version": self.SCHEMA_VERSION, "nodes": self.to_dict()["nodes"],
            "svg_nodes": svg_ids, "non_svg_nodes": non_svg_ids,
        }
