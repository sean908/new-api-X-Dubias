from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DeployTemplateTests(unittest.TestCase):
    def test_timer_has_daily_schedule_and_random_delay(self) -> None:
        timer = (ROOT / "deploy" / "lmdetect.timer").read_text(encoding="utf-8")
        self.assertIn("OnCalendar=*-*-* 03:15:00", timer)
        self.assertIn("RandomizedDelaySec=15m", timer)
        self.assertIn("Persistent=true", timer)

    def test_service_defaults_to_dry_run(self) -> None:
        service = (ROOT / "deploy" / "lmdetect.service").read_text(encoding="utf-8")
        exec_start = next(
            line for line in service.splitlines() if line.startswith("ExecStart=")
        )
        self.assertTrue(exec_start.endswith(" run"))
        self.assertNotIn("--apply", exec_start)

    def test_service_has_writable_npm_cache_and_state_directories(self) -> None:
        service = (ROOT / "deploy" / "lmdetect.service").read_text(encoding="utf-8")
        self.assertIn(
            "Environment=NPM_CONFIG_CACHE=/opt/lmdetect/cache/npm",
            service,
        )
        read_write_paths = next(
            line for line in service.splitlines() if line.startswith("ReadWritePaths=")
        )
        for path in (
            "/opt/lmdetect/cache",
            "/opt/lmdetect/data",
            "/opt/lmdetect/logs",
            "/opt/lmdetect/reports",
        ):
            self.assertIn(path, read_write_paths)

    def test_service_reaps_detect_process_group_on_stop(self) -> None:
        service = (ROOT / "deploy" / "lmdetect.service").read_text(encoding="utf-8")
        self.assertIn("KillMode=control-group", service)
        self.assertIn("KillSignal=SIGINT", service)


if __name__ == "__main__":
    unittest.main()
