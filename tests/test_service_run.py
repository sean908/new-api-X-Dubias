from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from typing import Any

from lmdetect.service import Service


class FakeNewApi:
    def __init__(self, channels: list[dict[str, Any]]) -> None:
        self.channels = {int(item["id"]): item for item in channels}
        self.writes: list[dict[str, Any]] = []
        self.read_count = 0

    def version(self) -> str:
        return "v0.9.2"

    def fixed_model_ids(self, channel_id: int) -> list[str]:
        return ["gpt-6.1-sol"]

    def get_channel(self, channel_id: int) -> dict[str, Any]:
        self.read_count += 1
        return json.loads(json.dumps(self.channels[channel_id]))

    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        self.writes.append(json.loads(json.dumps(channel)))
        self.channels[int(channel["id"])] = json.loads(json.dumps(channel))
        return self.get_channel(int(channel["id"]))


class FakeDetector:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail = False

    def reference_model_ids(self) -> list[str]:
        return ["gpt-6.1-sol-ref"]

    def detect(self, **kwargs: Any) -> dict[int, dict[str, Any]]:
        self.calls.append(kwargs)
        if self.fail:
            raise AssertionError("replay must not call the detector")
        result: dict[int, dict[str, Any]] = {}
        for channel in kwargs["channels"]:
            channel_id = int(channel["id"])
            score = 96.0 if channel_id == 9 else 91.0
            result[channel_id] = {
                "channel_id": channel_id,
                "status": "scored",
                "target_probability": score,
                "first_candidate": "gpt-6.1-sol-ref",
                "first_candidate_probability": score,
                "valid_samples": 3,
                "first_byte_ms": 100 + channel_id,
                "first_text_ms": 200 + channel_id,
                "first_text_to_complete_ms": 300,
                "detector_version": "lmfpd@0.0.1",
                "reference_bank_id": "bank-sha",
            }
        return result


class InterruptedDetector(FakeDetector):
    def detect(self, **kwargs: Any) -> dict[int, dict[str, Any]]:
        raise KeyboardInterrupt


class CredentialLeakingDetector(FakeDetector):
    def detect(self, **kwargs: Any) -> dict[int, dict[str, Any]]:
        return {
            int(channel["id"]): {
                "channel_id": int(channel["id"]),
                "status": "scored",
                "target_probability": 96.0,
                "valid_samples": 3,
                "details": (
                    f"model={kwargs['model_api_key']}; admin=fake-admin-token"
                ),
            }
            for channel in kwargs["channels"]
        }


class ReturnedInterruptDetector(FakeDetector):
    def detect(self, **kwargs: Any) -> dict[int, dict[str, Any]]:
        channel_ids = [int(channel["id"]) for channel in kwargs["channels"]]
        return {
            channel_ids[0]: {
                "channel_id": channel_ids[0],
                "status": "interrupted",
                "target_probability": None,
                "valid_samples": 0,
                "error": "detector process interrupted",
            },
            channel_ids[1]: {
                "channel_id": channel_ids[1],
                "status": "not_run",
                "target_probability": None,
                "valid_samples": 0,
                "error": "detection stopped after interruption",
            },
        }


class ServiceRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        config_path = self.root / "config.json"
        config_path.write_text(
            json.dumps(
                {
                    "mode": "dry_run",
                    "env_file": ".env",
                    "new_api": {
                        "base_url_env": "BASE_URL",
                        "model_api_key_env": "NEW_API_MODEL_API_KEY",
                        "admin_access_token_env": "NEW_API_ADMIN_TOKEN",
                    },
                    "target_model": "gpt-6.1-sol",
                    "reference_model_id": "gpt-6.1-sol-ref",
                    "channels": [
                        {"id": 9, "request_model": None, "provider_name": "p9"},
                        {"id": 13, "request_model": None, "provider_name": "p13"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (self.root / ".env").write_text(
            "BASE_URL=https://newapi.example/v1\n"
            f"NEW_API_MODEL_API_KEY={'fake-model-key'}\n"
            f"NEW_API_ADMIN_TOKEN={'fake-admin-token'}\n",
            encoding="utf-8",
        )
        self.new_api = FakeNewApi(
            [
                {
                    "id": 9,
                    "name": "mapped",
                    "key": "fake-channel-nine",
                    "models": "gpt-6.1-sol,other-model",
                    "model_mapping": json.dumps(
                        {"gpt-6.1-sol": "middle", "middle": "upstream-nine"}
                    ),
                    "priority": 7,
                    "weight": 30,
                },
                {
                    "id": 13,
                    "name": "direct",
                    "key": "channel-secret-thirteen",
                    "models": "gpt-6.1-sol,other-model",
                    "model_mapping": "{}",
                    "priority": 4,
                    "weight": 20,
                },
            ]
        )
        self.detector = FakeDetector()
        self.service = Service.from_paths(
            config_path,
            new_api=self.new_api,
            detector=self.detector,
        )

    def test_run_saves_report_and_history_then_replays_without_upstream_calls(
        self,
    ) -> None:
        report = self.service.run()

        self.assertEqual(report["schema"], "lmdetect-run-v1")
        self.assertEqual(report["mode"], "dry_run")
        self.assertEqual(self.new_api.writes, [])

        self.assertEqual(len(self.detector.calls), 1)
        call = self.detector.calls[0]
        self.assertEqual([item["id"] for item in call["channels"]], [9, 13])
        mapped = next(item for item in report["observations"] if item["channel_id"] == 9)
        self.assertEqual(
            mapped["mapping_chain"],
            ["gpt-6.1-sol", "middle", "upstream-nine"],
        )
        self.assertEqual(mapped["final_upstream_model"], "upstream-nine")
        self.assertEqual(report["application"]["status"], "dry_run")

        report_path = Path(report["report_path"])
        log_path = Path(report["log_path"])
        self.assertTrue(report_path.is_file())
        self.assertTrue(log_path.is_file())
        self.assertTrue((self.root / "data" / "lmdetect.sqlite3").is_file())
        json.loads(report_path.read_text(encoding="utf-8"))
        report_text = report_path.read_text(encoding="utf-8")
        log_text = log_path.read_text(encoding="utf-8")
        for text in (report_text, log_text):
            self.assertNotIn("fake-model-key", text)
            self.assertNotIn("fake-admin-token", text)
            self.assertNotIn("fake-channel-nine", text)

        read_count = self.new_api.read_count
        self.detector.fail = True
        replay = self.service.replay(report_path)
        self.assertEqual(replay["schema"], "lmdetect-run-v1")
        self.assertEqual(replay["replay"], True)
        self.assertEqual(replay["application"]["status"], "replay_only")
        self.assertEqual(self.new_api.read_count, read_count)
        self.assertEqual(self.new_api.writes, [])

    def test_interruption_is_saved_in_report_log_and_observations(self) -> None:
        self.service.detector = InterruptedDetector()

        report = self.service.run()

        self.assertEqual(report["application"]["status"], "interrupted")
        self.assertTrue(all(item["classification"] == "unscored" for item in report["observations"]))
        self.assertTrue(all(item.get("error") == "detection interrupted" for item in report["observations"]))
        log_text = Path(report["log_path"]).read_text(encoding="utf-8")
        self.assertIn('"status": "interrupted"', log_text)
        self.assertIn('"event": "channel_result"', log_text)

    def test_credentials_are_redacted_before_observations_are_saved_to_sqlite(self) -> None:
        self.service.detector = CredentialLeakingDetector()

        self.service.run()

        database_bytes = (self.root / "data" / "lmdetect.sqlite3").read_bytes()
        self.assertNotIn(b"fake-model-key", database_bytes)
        self.assertNotIn(b"fake-admin-token", database_bytes)

    def test_detector_reported_interrupt_marks_the_run_interrupted(self) -> None:
        self.service.detector = ReturnedInterruptDetector()

        report = self.service.run()

        self.assertEqual(report["application"]["status"], "interrupted")
        self.assertEqual(
            [item["status"] for item in report["observations"]],
            ["interrupted", "not_run"],
        )


    def test_sigterm_reaps_detector_process_group_and_saves_interruption(self) -> None:
        started = self.root / "child-started"
        finished = self.root / "orphan-finished"
        script = textwrap.dedent(
            """
            import json, os, sys
            from pathlib import Path
            from lmdetect.detector import run_command
            from lmdetect.service import Service
            from test_service_run import FakeDetector, FakeNewApi

            class ProcessDetector(FakeDetector):
                def detect(self, **kwargs):
                    child = (
                        "import os,time; from pathlib import Path; "
                        f"Path({sys.argv[2]!r}).write_text(str(os.getpgrp())); "
                        "time.sleep(0.8); "
                        f"Path({sys.argv[3]!r}).write_text('alive')"
                    )
                    parent = (
                        "import subprocess,sys,time; "
                        f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
                        "time.sleep(10)"
                    )
                    run_command([sys.executable, '-c', parent], env=os.environ.copy(), timeout=5)

            service = Service.from_paths(
                Path(sys.argv[1]),
                new_api=FakeNewApi([
                    {'id': 9, 'models': 'gpt-6.1-sol', 'model_mapping': '{}'},
                    {'id': 13, 'models': 'gpt-6.1-sol', 'model_mapping': '{}'},
                ]),
                detector=ProcessDetector(),
            )
            print(json.dumps(service.run()))
            """
        )
        project = Path(__file__).resolve().parents[1]
        worker = subprocess.Popen(
            [sys.executable, "-c", script, str(self.root / "config.json"), str(started), str(finished)],
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(project / "src"), str(project / "tests")])},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 5
            while not started.exists() and worker.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(started.exists(), "detector child did not start")
            worker.send_signal(signal.SIGTERM)
            stdout, stderr = worker.communicate(timeout=8)

            self.assertEqual(worker.returncode, 0, stderr)
            report = json.loads(stdout)
            self.assertEqual(report["application"]["status"], "interrupted")
            self.assertTrue(all(row["status"] == "interrupted" for row in report["observations"]))
            self.assertIn('"status": "interrupted"', Path(report["log_path"]).read_text())
            time.sleep(0.9)
            self.assertFalse(finished.exists())
        finally:
            if worker.poll() is None:
                worker.kill()
            worker.communicate(timeout=3)
            if started.exists():
                try:
                    os.killpg(int(started.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_sigterm_during_reference_bank_preflight_saves_interruption(self) -> None:
        started = self.root / "reference-child-started"
        finished = self.root / "reference-child-finished"
        script = textwrap.dedent(
            """
            import json, os, signal, sys, threading
            from pathlib import Path
            from lmdetect.detector import run_command
            from lmdetect.service import Service
            from test_service_run import FakeDetector, FakeNewApi

            class ReferenceDetector(FakeDetector):
                def reference_model_ids(self):
                    child = (
                        "import os,signal,time; from pathlib import Path; "
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                        f"Path({sys.argv[2]!r}).write_text(str(os.getpgrp())); "
                        "time.sleep(0.8); "
                        f"Path({sys.argv[3]!r}).write_text('alive')"
                    )
                    parent = (
                        "import subprocess,sys,time; "
                        f"subprocess.Popen([sys.executable, '-c', {child!r}], "
                        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
                        "time.sleep(10)"
                    )
                    timer = threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGTERM))
                    timer.start()
                    try:
                        run_command([sys.executable, '-c', parent], env=os.environ.copy(), timeout=5)
                    finally:
                        timer.cancel()
                        timer.join()

            service = Service.from_paths(
                Path(sys.argv[1]),
                new_api=FakeNewApi([
                    {'id': 9, 'models': 'gpt-6.1-sol', 'model_mapping': '{}'},
                    {'id': 13, 'models': 'gpt-6.1-sol', 'model_mapping': '{}'},
                ]),
                detector=ReferenceDetector(),
            )
            print(json.dumps(service.run()))
            """
        )
        project = Path(__file__).resolve().parents[1]
        worker = subprocess.Popen(
            [sys.executable, "-c", script, str(self.root / "config.json"), str(started), str(finished)],
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(project / "src"), str(project / "tests")])},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            stdout, stderr = worker.communicate(timeout=8)

            self.assertEqual(worker.returncode, 0, stderr)
            report = json.loads(stdout)
            self.assertEqual(report["application"]["status"], "interrupted")
            self.assertTrue(all(row["status"] == "interrupted" for row in report["observations"]))
            self.assertIn('"status": "interrupted"', Path(report["log_path"]).read_text())
            self.assertTrue(started.exists())
            time.sleep(0.9)
            self.assertFalse(finished.exists())
        finally:
            if worker.poll() is None:
                worker.kill()
            worker.communicate(timeout=3)
            if started.exists():
                try:
                    os.killpg(int(started.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    unittest.main()
