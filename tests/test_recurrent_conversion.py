from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from src.ai.native.recurrent_conversion import (
    assess_iq4_tensor_layout,
    choose_conversion_strategy,
    derive_qwen35_cache_dimensions,
    inspect_safetensors_checkpoint,
)


def qwen035_text_config():
    return {
        "hidden_size": 1024, "num_hidden_layers": 2,
        "num_attention_heads": 8, "num_key_value_heads": 2,
        "head_dim": 256, "linear_num_key_heads": 16,
        "linear_num_value_heads": 16, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        "attn_output_gate": True,
        "layer_types": ["linear_attention", "full_attention"],
    }


def qwen035_manifest():
    return {
        "schema_version": 1, "source_sha256": "a" * 64,
        "layer_count": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "layers": [
            {"layer": 0, "linear_attention": 4, "full_attention": 0},
            {"layer": 1, "linear_attention": 0, "full_attention": 4},
        ],
        "tensor_shapes": {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": [6144, 1024],
            "model.language_model.layers.0.linear_attn.conv1d.weight": [6144, 1, 4],
            "model.language_model.layers.0.linear_attn.in_proj_z.weight": [2048, 1024],
            "model.language_model.layers.0.linear_attn.A_log": [16],
            "model.language_model.layers.0.linear_attn.out_proj.weight": [1024, 2048],
            "model.language_model.layers.1.self_attn.q_proj.weight": [4096, 1024],
            "model.language_model.layers.1.self_attn.k_proj.weight": [512, 1024],
            "model.language_model.layers.1.self_attn.v_proj.weight": [512, 1024],
            "model.language_model.layers.1.self_attn.o_proj.weight": [1024, 2048],
        },
    }


class RecurrentConversionManifestTests(unittest.TestCase):
    def test_iq4_layout_assessment_separates_block_compatibility_from_quality(self):
        manifest = qwen035_manifest()
        assessment = assess_iq4_tensor_layout(manifest["tensor_shapes"])
        self.assertEqual(assessment["matrix_tensor_count"], 7)
        self.assertEqual(assessment["iq4_nl"]["compatible_tensor_count"], 7)
        self.assertEqual(assessment["iq4_xs"]["compatible_tensor_count"], 7)
        self.assertEqual(assessment["iq4_xs"]["incompatible_tensors"], [])
        self.assertEqual(assessment["non_matrix_tensor_counts_by_rank"], {"1": 1, "3": 1})
        self.assertEqual(assessment["quality_evidence"], "not_measured")
        self.assertEqual(assessment["decision"], "preserve_unquantized_source_master")

    def test_iq4_layout_assessment_flags_xs_alignment_without_claiming_quality(self):
        assessment = assess_iq4_tensor_layout({
            "linear.weight": [128, 992],
            "linear.conv1d.weight": [6144, 1, 4],
        })
        self.assertEqual(assessment["iq4_nl"]["compatible_tensor_count"], 1)
        self.assertEqual(assessment["iq4_xs"]["compatible_tensor_count"], 0)
        self.assertEqual(assessment["iq4_xs"]["incompatible_tensors"], ["linear.weight"])
        self.assertEqual(assessment["quality_evidence"], "not_measured")

    def _write_checkpoint(self, root: Path, *, bad_offsets: bool = False) -> Path:
        payload = struct.pack("<2f", 0.25, -0.5)
        header = {
            "model.layers.0.linear_attn.in_proj.weight": {
                "dtype": "F32", "shape": [2],
                "data_offsets": [0, 8 if not bad_offsets else 4],
            },
            "model.layers.1.self_attn.q_proj.weight": {
                "dtype": "F32", "shape": [2], "data_offsets": [8, 16],
            },
            "__metadata__": {"format": "pt"},
        }
        encoded = json.dumps(header, separators=(",", ":")).encode()
        path = root / "tiny.safetensors"
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload * 2)
        return path

    def test_manifest_reports_attention_families_and_conversion_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self._write_checkpoint(Path(temp))
            manifest = inspect_safetensors_checkpoint(path)
        self.assertEqual(manifest["tensor_count"], 2)
        self.assertIn("model.layers.0.linear_attn.in_proj.weight", manifest["tensor_shapes"])
        self.assertEqual(manifest["layer_types"], ["linear_attention", "full_attention"])
        self.assertEqual(manifest["layer_type_counts"], {
            "full_attention": 1, "linear_attention": 1,
        })
        self.assertEqual(manifest["conversion_contract"]["method"], "architecture_preserving_port")
        self.assertFalse(manifest["conversion_contract"]["direct_gru_weight_mapping"])
        self.assertEqual(manifest["conversion_contract"]["linear_attention_state"],
                         "explicit_gated_delta_net_recurrent_and_conv_state")
        strategy = choose_conversion_strategy(manifest)
        self.assertEqual(strategy["selected"], "architecture_preserving_hybrid_state_port")
        forced_recurrent = choose_conversion_strategy(manifest, pure_recurrent_only=True)
        self.assertEqual(forced_recurrent["selected"], "selective_teacher_student_distillation")
        self.assertEqual(len(manifest["source_sha256"]), 64)

    def test_qwen_state_layout_requires_config_and_matches_tensor_shapes(self):
        manifest = qwen035_manifest()
        self.assertEqual(derive_qwen35_cache_dimensions(manifest, text_config=qwen035_text_config()), {
            "batch_size": 1, "num_key_heads": 16, "num_value_heads": 16,
            "key_dim": 128, "value_dim": 128, "conv_channels": 6144,
            "conv_kernel_size": 4, "kv_heads": 2,
            "kv_key_dim": 256, "kv_value_dim": 256,
        })

    def test_qwen_state_layout_rejects_unverified_or_mismatched_head_config(self):
        with self.assertRaises(TypeError):
            derive_qwen35_cache_dimensions(qwen035_manifest())
        bad_config = {**qwen035_text_config(), "num_key_value_heads": 4}
        with self.assertRaisesRegex(ValueError, "full-attention KV projection"):
            derive_qwen35_cache_dimensions(qwen035_manifest(), text_config=bad_config)

    def test_mtp_layers_are_not_mixed_with_language_model_layers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payload = struct.pack("<3f", 0.1, 0.2, 0.3)
            header = {
                "model.language_model.layers.0.linear_attn.in_proj.weight": {
                    "dtype": "F32", "shape": [1], "data_offsets": [0, 4],
                },
                "model.language_model.layers.1.self_attn.q_proj.weight": {
                    "dtype": "F32", "shape": [1], "data_offsets": [4, 8],
                },
                "mtp.layers.0.self_attn.q_proj.weight": {
                    "dtype": "F32", "shape": [1], "data_offsets": [8, 12],
                },
            }
            encoded = json.dumps(header, separators=(",", ":")).encode()
            path = root / "language-and-mtp.safetensors"
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
            manifest = inspect_safetensors_checkpoint(path)
        self.assertEqual(manifest["tensor_count"], 3)
        self.assertEqual(manifest["layer_count"], 2)
        self.assertEqual(manifest["layer_types"], ["linear_attention", "full_attention"])

    def test_rejects_invalid_tensor_byte_extent(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self._write_checkpoint(Path(temp), bad_offsets=True)
            with self.assertRaisesRegex(ValueError, "byte length"):
                inspect_safetensors_checkpoint(path)

    def test_rejects_overlapping_tensor_ranges(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self._write_checkpoint(Path(temp))
            header_len = struct.unpack("<Q", path.read_bytes()[:8])[0]
            data = path.read_bytes()
            header = json.loads(data[8:8 + header_len])
            header["model.layers.1.self_attn.q_proj.weight"]["data_offsets"] = [4, 12]
            encoded = json.dumps(header, separators=(",", ":")).encode()
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data[8 + header_len:])
            with self.assertRaisesRegex(ValueError, "overlap"):
                inspect_safetensors_checkpoint(path)

    def test_rejects_out_of_bounds_offsets(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self._write_checkpoint(Path(temp))
            header_len = struct.unpack("<Q", path.read_bytes()[:8])[0]
            data = path.read_bytes()
            header = json.loads(data[8:8 + header_len])
            header["model.layers.0.linear_attn.in_proj.weight"]["data_offsets"] = [0, 999]
            encoded = json.dumps(header, separators=(",", ":")).encode()
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data[8 + header_len:])
            with self.assertRaisesRegex(ValueError, "out of bounds"):
                inspect_safetensors_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
