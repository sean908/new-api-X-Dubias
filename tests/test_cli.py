from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from typing import Any

from lmdetect.cli import main


class FakeService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def preflight(self) -> dict[str, Any]:
        self.calls.append(("preflight", None))
        return {"schema": "lmdetect-preflight-v1", "application_allowed": False}

    def run(self) -> dict[str, Any]:
        self.calls.append(("run", None))
        return {"schema": "lmdetect-run-v1", "run_id": "run-1"}

    def replay(self, path: Path) -> dict[str, Any]:
        self.calls.append(("replay", path))
        return {"schema": "lmdetect-run-v1", "run_id": "replay-1"}

    def rollback(self, change_id: str) -> dict[str, Any]:
        self.calls.append(("rollback", change_id))
        return {"status": "rolled_back", "change_id": change_id}


class CliTests(unittest.TestCase):
    def invoke(
        self,
        args: list[str],
        service: FakeService,
    ) -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(
                args,
                service_factory=lambda config, env_file, mode: service,
            )
        return code, stdout.getvalue(), stderr.getvalue()

    def test_commands_share_one_entrypoint_and_emit_machine_json(self) -> None:
        service = FakeService()

        code, stdout, stderr = self.invoke(
            ["--config", "custom.json", "preflight", "--json"],
            service,
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["schema"], "lmdetect-preflight-v1")
        self.assertEqual(stderr, "")

        code, stdout, _ = self.invoke(["run", "--apply", "--json"], service)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["run_id"], "run-1")

        code, stdout, _ = self.invoke(
            ["replay", "old-report.json", "--json"],
            service,
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["run_id"], "replay-1")

        code, stdout, _ = self.invoke(
            ["rollback", "change-123", "--json"],
            service,
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["status"], "rolled_back")
        self.assertEqual(
            [name for name, _ in service.calls],
            ["preflight", "run", "replay", "rollback"],
        )


if __name__ == "__main__":
    unittest.main()
