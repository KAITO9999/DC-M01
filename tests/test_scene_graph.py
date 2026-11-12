from __future__ import annotations

import unittest

from src.foundations.graphics.scene_graph import SceneGraph


class SceneGraphTests(unittest.TestCase):
    def test_text_2d_3d_and_animation_share_one_serializable_graph(self):
        scene = SceneGraph()
        scene.add_text("label", "DC-M01", transform={"x": 10, "y": 20})
        scene.add_path2d("outline", [
            {"op": "M", "x": 0, "y": 0},
            {"op": "L", "x": 20, "y": 0},
            {"op": "L", "x": 20, "y": 10},
            {"op": "Z"},
        ])
        scene.add_mesh3d("mesh", vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                         indices=[0, 1, 2])
        scene.add_animation("pulse", target="label", property_path="transform.scale",
                            keyframes=[{"time": 0.0, "value": 1.0},
                                       {"time": 1.0, "value": 1.2}])
        snapshot = scene.to_dict()
        self.assertEqual(len(snapshot["nodes"]), 4)
        self.assertEqual(scene.validate()["status"], "valid")
        self.assertEqual(scene.export_svg().count("<text"), 1)
        self.assertIn("mesh", scene.export_data()["non_svg_nodes"])

    def test_scene_graph_rejects_duplicate_ids_and_invalid_mesh_indices(self):
        scene = SceneGraph()
        scene.add_text("label", "hello")
        with self.assertRaises(ValueError):
            scene.add_text("label", "duplicate")
        with self.assertRaises(ValueError):
            scene.add_mesh3d("bad", vertices=[[0, 0, 0]], indices=[0, 2, 0])

    def test_animation_keyframes_must_be_finite_and_monotonic(self):
        scene = SceneGraph()
        scene.add_text("text", "motion")
        with self.assertRaises(ValueError):
            scene.add_animation("bad", target="text", property_path="x",
                                keyframes=[{"time": 1.0, "value": 1},
                                           {"time": 0.0, "value": 2}])


    def test_layer_palette_contour_and_region_render_in_stable_z_order(self):
        scene = SceneGraph()
        scene.add_layer("line", name="Line art", role="line", z_index=20)
        scene.add_layer("flat", name="Flat colors", role="flat", z_index=10)
        scene.add_palette("palette", {"skin": "#F2C7A5", "ink": "#202020"})
        scene.add_contour(
            "face_outline",
            [
                {"op": "M", "x": 10, "y": 10},
                {"op": "L", "x": 30, "y": 10},
                {"op": "L", "x": 30, "y": 30},
                {"op": "L", "x": 10, "y": 30},
                {"op": "Z"},
            ],
            layer_id="line", stroke_color="#202020", stroke_width=2,
        )
        scene.add_region(
            "face", contour_id="face_outline", palette_id="palette",
            color_id="skin", layer_id="flat", region_kind="part",
        )
        svg = scene.export_svg()
        self.assertLess(svg.index('fill="#f2c7a5"'), svg.index('stroke="#202020"'))
        self.assertIn('stroke-width="2"', svg)
        self.assertEqual(scene.validate()["status"], "valid")
        self.assertIn("face", scene.export_data()["svg_nodes"])

    def test_scene_graph_rejects_invalid_layer_palette_and_region_references(self):
        scene = SceneGraph()
        with self.assertRaisesRegex(ValueError, "layer"):
            scene.add_contour("contour", [{"op": "M", "x": 0, "y": 0}, {"op": "Z"}], layer_id="missing")
        with self.assertRaisesRegex(ValueError, "color"):
            scene.add_palette("bad_palette", {"skin": "not-a-color"})
        scene.add_layer("flat", name="Flat", role="flat")
        scene.add_palette("palette", {"skin": "#ffffff"})
        scene.add_contour("outline", [{"op": "M", "x": 0, "y": 0}, {"op": "L", "x": 1, "y": 1}, {"op": "Z"}], layer_id="flat")
        with self.assertRaisesRegex(ValueError, "color_id"):
            scene.add_region("region", contour_id="outline", palette_id="palette", color_id="missing")

    def test_scene_graph_round_trips_legacy_v1_and_current_v2(self):
        legacy = {
            "schema_version": 1,
            "nodes": [{"id": "old", "type": "TEXT", "payload": {
                "text": "legacy", "transform": {}, "style": {},
            }}],
        }
        restored_legacy = SceneGraph.from_dict(legacy)
        self.assertEqual(restored_legacy.to_dict()["schema_version"], SceneGraph.SCHEMA_VERSION)
        self.assertEqual(restored_legacy.export_svg().count("legacy"), 1)
        current = SceneGraph()
        current.add_layer("layer", name="Line", role="line")
        restored_current = SceneGraph.from_dict(current.to_dict())
        self.assertEqual(restored_current.validate()["status"], "valid")

    def test_hidden_layer_is_omitted_and_svg_is_deterministic_xml(self):
        import xml.etree.ElementTree as ET

        scene = SceneGraph()
        scene.add_layer("hidden", name="Hidden", role="shadow", visible=False)
        scene.add_contour(
            "hidden_contour",
            [{"op": "M", "x": 0, "y": 0}, {"op": "L", "x": 2, "y": 2}],
            layer_id="hidden", closed=False,
        )
        scene.add_text("visible", "<safe>")
        first = scene.export_svg()
        self.assertEqual(first, scene.export_svg())
        self.assertNotIn("hidden_contour", first)
        self.assertNotIn("stroke=", first)
        self.assertIn("&lt;safe&gt;", first)
        ET.fromstring(first)

    def test_scene_snapshot_rejects_malformed_node_types_and_region_links(self):
        malformed = {
            "schema_version": 2,
            "nodes": [{"id": "bad", "type": [], "payload": {}}],
        }
        with self.assertRaises(ValueError):
            SceneGraph.from_dict(malformed)
        malformed_links = {
            "schema_version": 2,
            "nodes": [
                {"id": "layer", "type": "LAYER", "payload": {
                    "name": "Flat", "role": "flat", "z_index": 0, "visible": True, "opacity": 1.0,
                }},
                {"id": "palette", "type": "PALETTE", "payload": {"colors": {"a": "#ffffff"}}},
                {"id": "contour", "type": "CONTOUR", "payload": {
                    "commands": [{"op": "M", "x": 0.0, "y": 0.0}, {"op": "L", "x": 1.0, "y": 1.0}, {"op": "Z"}],
                    "layer_id": "layer", "closed": True, "stroke_color": "#000000", "stroke_width": 1.0,
                }},
                {"id": "region", "type": "REGION", "payload": {
                    "contour_id": "contour", "palette_id": "palette", "color_id": "a", "layer_id": "layer",
                    "region_kind": "object", "adjacent_to": [["not", "a", "region"]], "contained_by": None,
                }},
            ],
        }
        with self.assertRaises(ValueError):
            SceneGraph.from_dict(malformed_links)

    def test_scene_graph_rejects_cyclic_region_containment_on_validation(self):
        scene = SceneGraph()
        scene.add_layer("layer", name="Flat", role="flat")
        scene.add_palette("palette", {"a": "#ffffff"})
        scene.add_contour("a_contour", [{"op": "M", "x": 0, "y": 0}, {"op": "L", "x": 1, "y": 1}, {"op": "Z"}], layer_id="layer")
        scene.add_contour("b_contour", [{"op": "M", "x": 0, "y": 0}, {"op": "L", "x": 1, "y": 1}, {"op": "Z"}], layer_id="layer")
        scene.add_region("a", contour_id="a_contour", palette_id="palette", color_id="a", contained_by="b")
        scene.add_region("b", contour_id="b_contour", palette_id="palette", color_id="a", contained_by="a")
        self.assertEqual(scene.validate()["status"], "invalid")
        with self.assertRaisesRegex(ValueError, "invalid"):
            scene.export_svg()


if __name__ == "__main__":
    unittest.main()
