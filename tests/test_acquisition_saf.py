import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.acquisition import AcquisitionBroker, AcquisitionError
from src.ai.native.teacher_data import TeacherDataset
from src.core_runtime.providers import ProviderManifest, ProviderRegistry
from src.core_runtime.saf import (
    SAFProviderSelector,
    SAFSelectionError,
    SAFUnavailableError,
)
from src.foundations.runtime.feature_freeze import FeatureFreezeController


class _FakeTransport:
    def __init__(self, payload: bytes, content_type: str = "application/x-ndjson"):
        self.payload = payload
        self.content_type = content_type
        self.calls = []

    def fetch_jsonl(self, *, url, source, max_bytes):
        self.calls.append((url, source["id"], max_bytes))
        return self.payload, self.content_type


class AcquisitionBrokerTests(unittest.TestCase):
    def _config(self, root: Path, **changes):
        network_acquisition_enabled = changes.pop("network_acquisition_enabled", False)
        source = {
            "id": "demo",
            "title": "Demo dataset",
            "allowed_hosts": ["dataset.example.org"],
            "allowed_path_prefixes": ["/datasets/"],
            "license": "CC0-1.0",
            "attribution": "Demo dataset authors",
            "dataset_version": "v1",
            "source_type": "fixture_dataset",
            "teacher_model": "fixture-teacher",
            "curation_model": "fixture-curator",
            "curation_model_role": "fixture-scoring",
            "model_description_requirement": "not_required",
            "output_training_rights": "fixture-approved",
            "max_bytes": 1024 * 1024,
        }
        source.update(changes)
        path = root / "sources.json"
        path.write_text(
            json.dumps({
                "network_acquisition_enabled": network_acquisition_enabled,
                "sources": [source],
            }),
            encoding="utf-8",
        )
        return path

    def test_acquire_creates_unapproved_provenance_tagged_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"prompt":"Compute 6*7","completion":"42","expected_answer":"42"}'
            dataset = TeacherDataset(root / "data" / "teachers.jsonl")
            broker = AcquisitionBroker(
                sources_path=self._config(root),
                dataset=dataset,
            )
            result = broker.ingest_jsonl_payload(
                source_id="demo", url="https://dataset.example.org/datasets/math.jsonl",
                body=payload, content_type="application/jsonl",
            )
            self.assertEqual(result["candidates_created"], 1)
            self.assertEqual(result["auto_approved"], 0)
            row = dataset.list()[0]
            self.assertEqual(row["status"], "candidate")
            self.assertEqual(row["metadata"]["license"], "CC0-1.0")
            self.assertEqual(row["metadata"]["attribution"], "Demo dataset authors")
            self.assertEqual(row["metadata"]["source_policy"]["teacher_model"], "fixture-teacher")
            self.assertEqual(row["metadata"]["source_policy"]["curation_model"], "fixture-curator")
            self.assertEqual(row["metadata"]["source_policy"]["curation_model_role"], "fixture-scoring")
            self.assertEqual(row["metadata"]["source_policy"]["model_description_requirement"], "not_required")
            self.assertEqual(row["metadata"]["source_policy"]["output_training_rights"], "fixture-approved")
            self.assertEqual(dataset.evaluate(row["id"])["validation"]["status"], "passed")

    def test_local_import_auto_attaches_track_specific_training_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(
                root,
                source_type="raw_text_corpus",
                target_tracks=["H-Net", "HMDLM masked-diffusion candidate"],
                target_skills=["Japanese continuous text"],
            )
            dataset = TeacherDataset(root / "teachers.jsonl")
            broker = AcquisitionBroker(sources_path=config, dataset=dataset)
            result = broker.ingest_jsonl_payload(
                source_id="demo",
                url="https://dataset.example.org/datasets/text.jsonl",
                body=b'{"prompt":"source","completion":"text"}',
                content_type="application/jsonl",
            )
            row = dataset.list()[0]
            self.assertEqual(result["candidates_created"], 1)
            self.assertEqual(
                {item["track_id"] for item in row["metadata"]["training_recipes"]},
                {"hnet", "hmdlm"},
            )
            self.assertEqual(row["status"], "candidate")
            self.assertEqual(dataset.approved_track_examples(), [])

    def test_planned_catalog_source_cannot_be_ingested_before_explicit_enablement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root, planned_only=True, fetch_enabled=False)
            dataset = TeacherDataset(root / "teachers.jsonl")
            broker = AcquisitionBroker(sources_path=config, dataset=dataset)
            with self.assertRaisesRegex(AcquisitionError, "catalog-only"):
                broker.ingest_jsonl_payload(
                    source_id="demo", url="https://dataset.example.org/datasets/a.jsonl",
                    body=b'{"prompt":"p","completion":"c"}',
                    content_type="application/jsonl",
                )
            with self.assertRaisesRegex(AcquisitionError, "catalog-only"):
                broker.acquire_jsonl(
                    source_id="demo", url="https://dataset.example.org/datasets/a.jsonl",
                )
            self.assertEqual(dataset.list(), [])

    def test_default_external_http_acquisition_is_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = AcquisitionBroker(sources_path=self._config(root),
                                       dataset=TeacherDataset(root / "teachers.jsonl"))
            with self.assertRaisesRegex(AcquisitionError, "HTTP acquisition is frozen"):
                broker.acquire_jsonl(source_id="demo", url="https://dataset.example.org/datasets/a.jsonl")

    def test_non_allowlisted_host_redirect_insecure_url_and_unknown_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = AcquisitionBroker(
                sources_path=self._config(root),
                dataset=TeacherDataset(root / "teachers.jsonl"),
            )
            for source_id, url in [
                ("demo", "https://evil.example.com/datasets/a.jsonl"),
                ("demo", "http://dataset.example.org/datasets/a.jsonl"),
                ("missing", "https://dataset.example.org/datasets/a.jsonl"),
            ]:
                with self.subTest(url=url), self.assertRaises(AcquisitionError):
                    broker.acquire_jsonl(source_id=source_id, url=url)

    def test_source_url_rejects_ip_literals_encoded_traversal_and_prefix_confusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = AcquisitionBroker(
                sources_path=self._config(root),
                dataset=TeacherDataset(root / "teachers.jsonl"),
            )
            rejected_urls = [
                "https://dataset.example.org/datasets_evil/a.jsonl",
                "https://dataset.example.org/datasets/../private.jsonl",
                "https://dataset.example.org/datasets/%2e%2e/private.jsonl",
                "https://dataset.example.org/datasets/%25252e%25252e/private.jsonl",
                "https://dataset.example.org./datasets/a.jsonl",
                "https://dataset.example.org/datasets\\private.jsonl",
            ]
            for url in rejected_urls:
                with self.subTest(url=url), self.assertRaises(AcquisitionError):
                    broker._validate_source_url(url, broker._sources()["demo"])

            ip_source = {"allowed_hosts": ["127.0.0.1"], "allowed_path_prefixes": ["/datasets/"]}
            with self.assertRaisesRegex(AcquisitionError, "IP-literal"):
                broker._validate_source_url("https://127.0.0.1/datasets/a.jsonl", ip_source)

    def test_host_network_switch_blocks_transport_even_when_feature_gate_is_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"prompt":"Compute 6*7","completion":"42"}\n'
            import hashlib
            policy = FeatureFreezeController(root / "feature-freeze.json")
            policy.set_frozen("learning.dataset.acquire", False, reason="test-only gate isolation")
            transport = _FakeTransport(payload)
            broker = AcquisitionBroker(
                sources_path=self._config(
                    root,
                    network_acquisition_enabled=False,
                    resource_type="dataset",
                    fetch_enabled=True,
                    planned_only=False,
                    approved_for_bounded_fetch=True,
                    revision="c" * 40,
                    revision_pinned=True,
                    allowed_path_prefixes=["/datasets/cccccccccccccccccccccccccccccccccccccccc/"],
                    sha256=hashlib.sha256(payload).hexdigest(),
                    formats=["jsonl"],
                ),
                dataset=TeacherDataset(root / "teachers.jsonl"),
                freeze_policy=policy,
                transport=transport,
            )
            with self.assertRaisesRegex(AcquisitionError, "host source policy"):
                broker.acquire_jsonl(
                    source_id="demo",
                    url="https://dataset.example.org/datasets/cccccccccccccccccccccccccccccccccccccccc/math.jsonl",
                )
            self.assertEqual(transport.calls, [])
            self.assertEqual(broker.dataset.list(), [])

    def test_bounded_https_acquisition_creates_unapproved_provenance_tagged_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"prompt":"Compute 6*7","completion":"42"}\n'
            import hashlib
            digest = hashlib.sha256(payload).hexdigest()
            dataset = TeacherDataset(root / "teachers.jsonl")
            policy = FeatureFreezeController(root / "feature-freeze.json")
            policy.set_frozen("learning.dataset.acquire", False, reason="test-only bounded fixture")
            source_path = self._config(
                root,
                network_acquisition_enabled=True,
                resource_type="dataset",
                fetch_enabled=True,
                planned_only=False,
                approved_for_bounded_fetch=True,
                revision="a" * 40,
                revision_pinned=True,
                allowed_path_prefixes=["/datasets/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"],
                sha256=digest,
                formats=["jsonl"],
            )
            transport = _FakeTransport(payload)
            broker = AcquisitionBroker(
                sources_path=source_path,
                dataset=dataset,
                freeze_policy=policy,
                transport=transport,
            )
            result = broker.acquire_jsonl(
                source_id="demo",
                url="https://dataset.example.org/datasets/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/math.jsonl",
            )
            self.assertEqual(result["candidates_created"], 1)
            self.assertEqual(result["auto_approved"], 0)
            self.assertTrue(result["network_access_performed"])
            row = dataset.list()[0]
            self.assertEqual(row["status"], "candidate")
            self.assertTrue(row["metadata"]["network_access_performed"])
            self.assertEqual(row["metadata"]["trust_zone"], "untrusted_external_dataset")
            self.assertEqual(row["metadata"]["source_revision"], "a" * 40)
            self.assertEqual(row["metadata"]["acquisition"], "https_allowlisted_jsonl_v1")
            self.assertEqual(len(transport.calls), 1)

    def test_bounded_https_acquisition_rejects_sha256_mismatch_without_ingesting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"prompt":"Compute 6*7","completion":"42"}\n'
            policy = FeatureFreezeController(root / "feature-freeze.json")
            policy.set_frozen("learning.dataset.acquire", False, reason="test-only bounded fixture")
            broker = AcquisitionBroker(
                sources_path=self._config(
                    root,
                    network_acquisition_enabled=True,
                    resource_type="dataset",
                    fetch_enabled=True,
                    planned_only=False,
                    approved_for_bounded_fetch=True,
                    revision="b" * 40,
                    revision_pinned=True,
                    allowed_path_prefixes=["/datasets/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/"],
                    sha256="0" * 64,
                    formats=["jsonl"],
                ),
                dataset=TeacherDataset(root / "teachers.jsonl"),
                freeze_policy=policy,
                transport=_FakeTransport(payload),
            )
            with self.assertRaisesRegex(AcquisitionError, "SHA-256"):
                broker.acquire_jsonl(
                    source_id="demo",
                    url="https://dataset.example.org/datasets/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/math.jsonl",
                )
            self.assertEqual(broker.dataset.list(), [])

    def test_bounded_https_acquisition_rejects_mutable_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"prompt":"Compute 6*7","completion":"42"}\n'
            import hashlib
            policy = FeatureFreezeController(root / "feature-freeze.json")
            policy.set_frozen("learning.dataset.acquire", False, reason="test-only bounded fixture")
            broker = AcquisitionBroker(
                sources_path=self._config(
                    root,
                    network_acquisition_enabled=True,
                    resource_type="dataset",
                    fetch_enabled=True,
                    planned_only=False,
                    approved_for_bounded_fetch=True,
                    revision="main",
                    revision_pinned=True,
                    allowed_path_prefixes=["/datasets/main/"],
                    sha256=hashlib.sha256(payload).hexdigest(),
                    formats=["jsonl"],
                ),
                dataset=TeacherDataset(root / "teachers.jsonl"),
                freeze_policy=policy,
                transport=_FakeTransport(payload),
            )
            with self.assertRaisesRegex(AcquisitionError, "mutable branch"):
                broker.acquire_jsonl(
                    source_id="demo",
                    url="https://dataset.example.org/datasets/main/math.jsonl",
                )

    def test_source_without_license_is_rejected_before_fetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = AcquisitionBroker(
                sources_path=self._config(root, license=""),
                dataset=TeacherDataset(root / "teachers.jsonl"),
            )
            with self.assertRaisesRegex(AcquisitionError, "license"):
                broker.acquire_jsonl(
                    source_id="demo",
                    url="https://dataset.example.org/datasets/a.jsonl",
                )

    def test_saf_planner_output_is_validated_and_never_fetches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = AcquisitionBroker(
                sources_path=self._config(root),
                dataset=TeacherDataset(root / "teachers.jsonl"),
            )
            result = broker.suggest_from_gaps(
                gaps=["Japanese structured output"],
                planner=lambda request: {"proposals": [{
                    "source_id": "demo",
                    "url": "https://dataset.example.org/datasets/ja.jsonl",
                    "purpose": "structured output examples",
                }]},
            )
            self.assertEqual(len(result["proposals"]), 1)
            self.assertFalse(result["fetch_performed"])
            self.assertTrue(result["requires_explicit_acquisition"])


class SAFProviderSelectorTests(unittest.TestCase):
    def setUp(self):
        self.registry = ProviderRegistry([
            ProviderManifest(
                id="trusted-local",
                title="Trusted",
                family="native",
                capabilities=("chat",),
                entrypoint="builtins:dict",
            ),
        ])

    def test_missing_saf_blocks_selection_without_fallback(self):
        selector = SAFProviderSelector(None, self.registry)
        with self.assertRaises(SAFUnavailableError):
            selector.select(task="perform chat", capability="chat")

    def test_saf_result_must_name_a_registered_trusted_provider(self):
        selector = SAFProviderSelector(
            lambda request: {"provider_id": "unknown"},
            self.registry,
        )
        with self.assertRaises(SAFSelectionError):
            selector.select(task="perform chat", capability="chat")

    def test_trusted_saf_selection_is_reported_with_saf_as_source(self):
        selector = SAFProviderSelector(
            lambda request: {"provider_id": "trusted-local", "reason": "supports chat"},
            self.registry,
        )
        result = selector.select(task="perform chat", capability="chat")
        self.assertEqual(result["selection_system"], "SAF")
        self.assertEqual(result["provider_id"], "trusted-local")


if __name__ == "__main__":
    unittest.main()
