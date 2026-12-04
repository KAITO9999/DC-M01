import json
import tempfile
import unittest
from pathlib import Path

from src.ai.native.acquisition import AcquisitionBroker, AcquisitionError
from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.ai.native.teacher_data import TeacherDataset
from src.core_runtime.providers import ProviderManifest, ProviderRegistry
from src.core_runtime.saf import SAFProviderSelector, SAFUnavailableError, SAFSelectionError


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
        source = {
            "id": "demo",
            "title": "Demo dataset",
            "allowed_hosts": ["dataset.example.org"],
            "allowed_path_prefixes": ["/datasets/"],
            "license": "CC0-1.0",
            "attribution": "Demo dataset authors",
            "dataset_version": "v1",
            "max_bytes": 1024 * 1024,
        }
        source.update(changes)
        path = root / "sources.json"
        path.write_text(json.dumps({"sources": [source]}), encoding="utf-8")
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
            self.assertEqual(dataset.evaluate(row["id"])["validation"]["status"], "passed")

    def test_default_external_http_acquisition_is_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = AcquisitionBroker(sources_path=self._config(root),
                                       dataset=TeacherDataset(root / "teachers.jsonl"))
            with self.assertRaisesRegex(AcquisitionError, "bounded HTTP dataset acquisition is frozen"):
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


    def test_bounded_https_acquisition_requires_host_gate_and_keeps_rows_unapproved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"prompt":"Compute 6*7","completion":"42"}\\n'
            digest = __import__("hashlib").sha256(payload).hexdigest()
            dataset = TeacherDataset(root / "teachers.jsonl")
            policy = FeatureFreezeController(root / "feature-freeze.json")
            policy.set_frozen("learning.dataset.acquire", False, reason="test-only bounded fixture")
            source_path = self._config(
                root,
                approved_for_bounded_fetch=True,
                resource_type="dataset",
                revision="a" * 40,
                revision_pinned=True,
                sha256=digest,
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
                url="https://dataset.example.org/datasets/math.jsonl",
            )
            self.assertEqual(result["candidates_created"], 1)
            self.assertEqual(result["auto_approved"], 0)
            self.assertTrue(result["network_access_performed"])
            row = dataset.list()[0]
            self.assertEqual(row["status"], "candidate")
            self.assertTrue(row["metadata"]["network_access_performed"])
            self.assertEqual(row["metadata"]["trust_zone"], "untrusted_external_dataset")
            self.assertEqual(row["metadata"]["source_revision"], "a" * 40)
            self.assertEqual(len(transport.calls), 1)

    def test_bounded_https_acquisition_rejects_sha256_mismatch_without_ingesting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"prompt":"Compute 6*7","completion":"42"}\\n'
            dataset = TeacherDataset(root / "teachers.jsonl")
            policy = FeatureFreezeController(root / "feature-freeze.json")
            policy.set_frozen("learning.dataset.acquire", False, reason="test-only bounded fixture")
            source_path = self._config(
                root,
                approved_for_bounded_fetch=True,
                resource_type="dataset",
                revision="b" * 40,
                revision_pinned=True,
                sha256="0" * 64,
            )
            broker = AcquisitionBroker(
                sources_path=source_path,
                dataset=dataset,
                freeze_policy=policy,
                transport=_FakeTransport(payload),
            )
            with self.assertRaisesRegex(AcquisitionError, "SHA-256"):
                broker.acquire_jsonl(
                    source_id="demo",
                    url="https://dataset.example.org/datasets/math.jsonl",
                )
            self.assertEqual(dataset.list(), [])

    def test_bounded_https_acquisition_rejects_mutable_revision_even_when_gate_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b'{"prompt":"Compute 6*7","completion":"42"}\\n'
            import hashlib
            policy = FeatureFreezeController(root / "feature-freeze.json")
            policy.set_frozen("learning.dataset.acquire", False, reason="test-only bounded fixture")
            broker = AcquisitionBroker(
                sources_path=self._config(
                    root,
                    approved_for_bounded_fetch=True,
                    resource_type="dataset",
                    revision="main",
                    revision_pinned=True,
                    sha256=hashlib.sha256(payload).hexdigest(),
                ),
                dataset=TeacherDataset(root / "teachers.jsonl"),
                freeze_policy=policy,
                transport=_FakeTransport(payload),
            )
            with self.assertRaisesRegex(AcquisitionError, "mutable branch"):
                broker.acquire_jsonl(
                    source_id="demo",
                    url="https://dataset.example.org/datasets/math.jsonl",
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
