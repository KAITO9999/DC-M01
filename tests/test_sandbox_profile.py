import unittest

from src.foundations.execution.sandbox_profile import (
    DEFAULT_PROFILE,
    SandboxProfileError,
    validate_sandbox_profile,
    resource_reward_decay,
)


class SandboxProfileTests(unittest.TestCase):
    def setUp(self):
        self.host = {
            "available_memory_mb": 3072,
            "free_disk_mb": 9000,
            "online_cpu_count": 8,
            "gpu_available": False,
            "gpu_memory_mb": None,
        }

    def test_default_profile_fits_current_capacity_snapshot(self):
        result = validate_sandbox_profile(DEFAULT_PROFILE, self.host)
        self.assertEqual(result["profile"]["memory_mb"], 1024)
        self.assertEqual(result["profile"]["cpu_cores"], 2)
        self.assertLessEqual(result["profile"]["storage_mb"], self.host["free_disk_mb"])
        self.assertFalse(result["enforcement"]["gpu_memory_limit"])
        self.assertFalse(result["enforcement"]["memory_limit"])

    def test_rejects_memory_above_available_capacity(self):
        profile = dict(DEFAULT_PROFILE, memory_mb=3073)
        with self.assertRaisesRegex(SandboxProfileError, "available memory"):
            validate_sandbox_profile(profile, self.host)

    def test_rejects_storage_above_free_disk(self):
        profile = dict(DEFAULT_PROFILE, storage_mb=9001)
        with self.assertRaisesRegex(SandboxProfileError, "free disk"):
            validate_sandbox_profile(profile, self.host)

    def test_rejects_cpu_count_above_online_capacity(self):
        profile = dict(DEFAULT_PROFILE, cpu_cores=9)
        with self.assertRaisesRegex(SandboxProfileError, "online CPU"):
            validate_sandbox_profile(profile, self.host)

    def test_store_rejects_non_object_saved_profile(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from src.foundations.execution.sandbox_profile import SandboxProfileStore
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text("[]", encoding="utf-8")
            store = SandboxProfileStore(path, capacity_provider=lambda _root: self.host)
            with self.assertRaisesRegex(SandboxProfileError, "saved profile must be a JSON object"):
                store.read()

    def test_fails_closed_when_host_capacity_cannot_be_measured(self):
        with self.assertRaisesRegex(SandboxProfileError, "available memory could not be measured"):
            validate_sandbox_profile(DEFAULT_PROFILE, {"available_memory_mb": None, "free_disk_mb": 9000, "online_cpu_count": 8})

    def test_resource_reward_decays_monotonically_after_verified_success(self):
        low = resource_reward_decay(1.0, {"cpu": 0.1, "memory": 0.1, "storage": 0.1, "gpu": 0.1})
        high = resource_reward_decay(1.0, {"cpu": 0.9, "memory": 0.9, "storage": 0.9, "gpu": 0.9})
        self.assertEqual(resource_reward_decay(1.0, {"cpu": 0, "memory": 0, "storage": 0, "gpu": 0})["decay_factor"], 1.0)
        self.assertGreater(low["adjusted_reward"], high["adjusted_reward"])
        self.assertGreater(high["adjusted_reward"], 0.0)

    def test_resource_reward_rejects_usage_outside_allocated_budget(self):
        with self.assertRaisesRegex(ValueError, r"usage.cpu must be in \[0, 1\]"):
            resource_reward_decay(1.0, {"cpu": 1.1, "memory": 0, "storage": 0, "gpu": 0})

    def test_rejects_unknown_or_invalid_fields(self):
        with self.assertRaisesRegex(SandboxProfileError, "unknown"):
            validate_sandbox_profile(dict(DEFAULT_PROFILE, shell=True), self.host)
        with self.assertRaises(SandboxProfileError):
            validate_sandbox_profile(dict(DEFAULT_PROFILE, gpu_percent=101), self.host)


if __name__ == "__main__":
    unittest.main()
