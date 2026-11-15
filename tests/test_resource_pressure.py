import tempfile
import unittest
from pathlib import Path

from src.foundations.execution.resource_pressure import (
    _read_psi,
    read_resource_pressure,
)


class ResourcePressureTests(unittest.TestCase):
    def test_reads_pressure_stalls_and_preserves_unavailable_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory) / "proc"
            (proc / "pressure").mkdir(parents=True)
            (proc / "meminfo").write_text(
                "MemTotal: 100000 kB\nMemAvailable: 5000 kB\n", encoding="ascii"
            )
            (proc / "pressure" / "cpu").write_text(
                "some avg10=27.50 avg60=3.00 avg300=1.00 total=10\n", encoding="ascii"
            )
            (proc / "pressure" / "memory").write_text(
                "some avg10=21.00 avg60=4.00 avg300=1.00 total=10\n", encoding="ascii"
            )
            result = read_resource_pressure(directory, proc_root=proc)
            self.assertEqual(result["cpu_pressure_pct"], 27.5)
            self.assertEqual(result["memory_pressure_pct"], 21.0)
            self.assertEqual(result["pressure_level"], "critical")
            self.assertTrue(result["cpu_busy"])
            self.assertIsNone(result["io_pressure_pct"])
            self.assertEqual(result["telemetry_source"], "proc_meminfo_statvfs_psi_loadavg_procstat_top_sysfs_thermal_kgsl")

    def test_storage_pressure_uses_absolute_free_space_as_well_as_percentage(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.foundations.execution.resource_pressure.os.statvfs",
            return_value=SimpleNamespace(f_blocks=237_000_000_000, f_frsize=1, f_bavail=11_000_000_000),
        ), patch("src.foundations.execution.resource_pressure.subprocess.run") as top:
            top.return_value.returncode = 1
            top.return_value.stdout = ""
            result = read_resource_pressure(directory, proc_root=Path(directory) / "missing")
            self.assertAlmostEqual(result["storage_free_percent"], 4.641, places=2)
            self.assertEqual(result["pressure_level"], "normal")

    def test_psi_parser_uses_some_avg10_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cpu"
            path.write_text(
                "some avg10=12.34 avg60=2.00 avg300=1.00 total=3\n"
                "full avg10=99.00 avg60=99.00 avg300=99.00 total=4\n",
                encoding="ascii",
            )
            self.assertEqual(_read_psi(path), 12.34)

    def test_missing_proc_telemetry_is_not_fabricated_as_zero(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory, patch("src.foundations.execution.resource_pressure.os.getloadavg", side_effect=OSError, create=True), patch("src.foundations.execution.resource_pressure.subprocess.run") as top:
            top.return_value.returncode = 1
            top.return_value.stdout = ""
            result = read_resource_pressure(directory, proc_root=Path(directory) / "missing")
            self.assertIsNone(result["ram_available_percent"])
            self.assertIsNone(result["cpu_pressure_pct"])
            self.assertIsNone(result["memory_pressure_pct"])
            self.assertIn(result["pressure_level"], {"normal", "elevated", "critical"})
            self.assertIsNone(result["cpu_busy"])
            self.assertEqual(result["cpu_busy_source"], "unavailable")

    def test_proc_stat_delta_estimates_cpu_utilization_without_fixed_polling(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory) / "proc"
            proc.mkdir()
            (proc / "stat").write_text("cpu 100 0 50 500 10 0 0 0\n", encoding="ascii")
            snapshot = read_resource_pressure(
                directory, proc_root=proc,
                previous_cpu_counters={"total": 560, "idle": 490},
            )
            self.assertEqual(snapshot["cpu_utilization_pct"], 80.0)
            self.assertFalse(snapshot["cpu_busy"])
            self.assertEqual(snapshot["cpu_busy_source"], "proc_stat_delta")

    def test_proc_stat_delta_flags_sustained_high_cpu_utilization(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory) / "proc"
            proc.mkdir()
            (proc / "stat").write_text("cpu 100 0 50 500 10 0 0 0\n", encoding="ascii")
            snapshot = read_resource_pressure(
                directory, proc_root=proc,
                previous_cpu_counters={"total": 560, "idle": 505},
            )
            self.assertEqual(snapshot["cpu_utilization_pct"], 95.0)
            self.assertTrue(snapshot["cpu_busy"])

    def test_top_snapshot_is_used_when_kernel_cpu_counters_are_hidden(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory, patch("src.foundations.execution.resource_pressure.os.getloadavg", side_effect=OSError, create=True), patch("src.foundations.execution.resource_pressure.subprocess.run") as top:
            top.return_value.returncode = 0
            top.return_value.stdout = "800%cpu 5%user 0%nice 5%sys 790%idle 0%iow 0%irq 0%sirq 0%host\n"
            result = read_resource_pressure(directory, proc_root=Path(directory) / "missing")
            self.assertEqual(result["cpu_utilization_pct"], 1.25)
            self.assertFalse(result["cpu_busy"])
            self.assertEqual(result["cpu_busy_source"], "top_snapshot")

    def test_reads_thermal_domains_and_gpu_utilization_without_filling_npu_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            sys_root = Path(directory) / "sys"
            thermal = sys_root / "class" / "thermal"
            for index, sensor_type, temperature in (
                (0, "cpu-0-0-0", "55200"),
                (1, "gpuss-0", "48100"),
                (2, "battery", "42200"),
                (3, "sys-therm-0", "46882"),
                (4, "qmx-0-0", "49600"),
                (5, "mmw1", "-273000"),
            ):
                zone = thermal / f"thermal_zone{index}"
                zone.mkdir(parents=True)
                (zone / "type").write_text(sensor_type, encoding="ascii")
                (zone / "temp").write_text(temperature, encoding="ascii")
            kgsl = sys_root / "class" / "kgsl" / "kgsl-3d0"
            kgsl.mkdir(parents=True)
            (kgsl / "gpu_busy_percentage").write_text("67\n", encoding="ascii")
            result = read_resource_pressure(directory, proc_root=Path(directory) / "missing", sys_root=sys_root)
            self.assertEqual(result["temperature_by_domain_c"]["cpu"], 55.2)
            self.assertEqual(result["temperature_by_domain_c"]["gpu"], 48.1)
            self.assertEqual(result["temperature_by_domain_c"]["battery"], 42.2)
            self.assertEqual(result["temperature_by_domain_c"]["device"], 46.882)
            self.assertEqual(result["temperature_by_domain_c"]["soc_other"], 49.6)
            self.assertEqual(result["gpu_utilization_pct"], 67.0)
            self.assertIsNone(result["npu_utilization_pct"])
            self.assertEqual(result["gpu_utilization_source"], "kgsl_gpu_busy_percentage")

    def test_hardware_trip_point_zones_are_not_counted_as_live_cpu_temperature(self):
        with tempfile.TemporaryDirectory() as directory:
            sys_root = Path(directory) / "sys"
            zone = sys_root / "class" / "thermal" / "thermal_zone0"
            zone.mkdir(parents=True)
            (zone / "type").write_text("cpu-hw-trip-0", encoding="ascii")
            (zone / "temp").write_text("105000", encoding="ascii")
            (zone / "trip_point_0_type").write_text("passive", encoding="ascii")
            (zone / "trip_point_0_temp").write_text("105000", encoding="ascii")
            result = read_resource_pressure(
                directory, proc_root=Path(directory) / "missing", sys_root=sys_root,
            )
            self.assertNotIn("cpu", result["temperature_by_domain_c"])
            self.assertEqual(result["thermal_sensor_count"], 0)
            self.assertEqual(result["excluded_non_live_thermal_sensor_count"], 1)

    def test_load_average_is_used_only_when_cpu_psi_is_unavailable(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory, patch("src.foundations.execution.resource_pressure.os.getloadavg", return_value=(8.0, 7.0, 6.0), create=True), patch("src.foundations.execution.resource_pressure.os.cpu_count", return_value=8):
            result = read_resource_pressure(directory, proc_root=Path(directory) / "missing")
            self.assertEqual(result["cpu_load_per_core_1m"], 1.0)
            self.assertTrue(result["cpu_busy"])
            self.assertEqual(result["cpu_busy_source"], "load_average_fallback")


if __name__ == "__main__":
    unittest.main()
