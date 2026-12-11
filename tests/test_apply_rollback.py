from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

from lmdetect.service import Service


class FakeNewApi:
    def __init__(self, channel: dict[str, Any]) -> None:
        self.channel = json.loads(json.dumps(channel))
        self.writes: list[dict[str, Any]] = []

    def version(self) -> str:
        return "v0.9.2"

    def fixed_model_ids(self, channel_id: int) -> list[str]:
        return ["gpt-6.1-sol", "other-model"]

    def get_channel(self, channel_id: int) -> dict[str, Any]:
        return json.loads(json.dumps(self.channel))

    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        self.writes.append(json.loads(json.dumps(channel)))
        self.channel.update(json.loads(json.dumps(channel)))
        return json.loads(json.dumps(self.channel))


class FailingWriteNewApi(FakeNewApi):
    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("channel write failed")


class RollbackMutatesProtectedFieldNewApi(FakeNewApi):
    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        result = super().update_channel(channel)
        if len(self.writes) == 2:
            self.channel["status"] = 0
        return result


class FailedPostWriteReadbackNewApi(FakeNewApi):
    def get_channel(self, channel_id: int) -> dict[str, Any]:
        if self.writes:
            raise RuntimeError("post-write readback failed")
        return super().get_channel(channel_id)

    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        self.writes.append(json.loads(json.dumps(channel)))
        self.channel.update(json.loads(json.dumps(channel)))
        return json.loads(json.dumps(self.channel))


class FakeDetector:
    def __init__(
        self,
        *,
        score: float = 96.0,
        during_detect: Callable[[], None] | None = None,
    ) -> None:
        self.score = score
        self.during_detect = during_detect

    def reference_model_ids(self) -> list[str]:
        return ["gpt-6.1-sol-ref"]

    def detect(self, **kwargs: Any) -> dict[int, dict[str, Any]]:
        if self.during_detect is not None:
            self.during_detect()
        channel_id = int(kwargs["channels"][0]["id"])
        return {
            channel_id: {
                "channel_id": channel_id,
                "status": "scored",
                "target_probability": self.score,
                "first_candidate": "gpt-6.1-sol-ref",
                "first_candidate_probability": self.score,
                "valid_samples": 3,
                "first_byte_ms": 100,
                "first_text_ms": 200,
                "first_text_to_complete_ms": 300,
                "detector_version": "lmfpd@0.0.1",
                "reference_bank_id": "bank-sha",
            }
        }


class ApplyRollbackTests(unittest.TestCase):
    def make_service(
        self,
        *,
        detector: FakeDetector,
        channel: dict[str, Any] | None = None,
        api_class: type[FakeNewApi] = FakeNewApi,
    ) -> tuple[Service, FakeNewApi, tempfile.TemporaryDirectory[str]]:
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        config_path = root / "config.json"
        config_path.write_text(
            json.dumps(
                {
                    "mode": "apply",
                    "env_file": ".env",
                    "new_api": {
                        "base_url_env": "BASE_URL",
                        "model_api_key_env": "NEW_API_MODEL_API_KEY",
                        "admin_access_token_env": "NEW_API_ADMIN_TOKEN",
                    },
                    "target_model": "gpt-6.1-sol",
                    "reference_model_id": "gpt-6.1-sol-ref",
                    "confirmed_capabilities": [
                        "management_write",
                        "management_scope",
                        "channel_field_updates",
                        "fixed_channel_permission",
                        "model_call_permission",
                        "alias_routing",
                        "alias_visibility",
                        "alias_billing",
                    ],
                    "channels": [
                        {"id": 21, "request_model": None, "provider_name": "provider-21"}
                    ],
                }
            ),
            encoding="utf-8",
        )
        (root / ".env").write_text(
            "BASE_URL=https://newapi.example/v1\n"
            f"NEW_API_MODEL_API_KEY={'fake-model-key'}\n"
            f"NEW_API_ADMIN_TOKEN={'fake-admin-token'}\n",
            encoding="utf-8",
        )
        api = api_class(
            channel
            or {
                "id": 21,
                "name": "safe-test",
                "key": "fake-channel-key",
                "status": 1,
                "type": 1,
                "models": "gpt-6.1-sol,other-model",
                "model_mapping": "{}",
                "priority": 7,
                "weight": 42,
            }
        )
        service = Service.from_paths(
            config_path,
            new_api=api,
            detector=detector,
        )
        return service, api, temp

    def test_apply_changes_only_numeric_fields_then_rolls_back_exact_values(
        self,
    ) -> None:
        service, api, temp = self.make_service(detector=FakeDetector())
        self.addCleanup(temp.cleanup)

        report = service.run()

        self.assertEqual(report["preflight"]["application_allowed"], True)
        self.assertEqual(report["application"]["status"], "applied")
        self.assertEqual(len(api.writes), 1)
        written = api.writes[0]
        self.assertEqual(written, {"id": 21, "priority": 100})
        change = report["application"]["changes"][0]
        self.assertEqual(change["before"], {"priority": 7})
        self.assertEqual(change["after"], {"priority": 100})
        self.assertNotIn("fake-channel-key", json.dumps(report))

        rollback = service.rollback(change["change_id"])
        self.assertEqual(rollback["status"], "rolled_back")
        self.assertEqual(api.channel["priority"], 7)
        self.assertEqual(api.channel["weight"], 42)
        self.assertEqual(api.writes[-1], {"id": 21, "priority": 7})

    def test_external_change_to_proposed_value_is_still_a_conflict(self) -> None:
        holder: dict[str, FakeNewApi] = {}

        def change_to_proposed_value() -> None:
            holder["api"].channel["priority"] = 100

        service, api, temp = self.make_service(
            detector=FakeDetector(during_detect=change_to_proposed_value)
        )
        holder["api"] = api
        self.addCleanup(temp.cleanup)

        report = service.run()

        self.assertEqual(report["application"]["status"], "conflict")
        self.assertEqual(report["application"]["changes"][0]["fields"], ["priority"])
        self.assertEqual(api.writes, [])

    def test_unknown_alias_capabilities_block_numeric_apply(self) -> None:
        for missing in ("alias_routing", "alias_visibility", "alias_billing"):
            with self.subTest(missing=missing):
                service, api, temp = self.make_service(detector=FakeDetector())
                self.addCleanup(temp.cleanup)
                service.config.raw["confirmed_capabilities"].remove(missing)

                report = service.run()

                self.assertEqual(report["application"]["status"], "blocked")
                self.assertIn(missing, report["preflight"]["blocking_capabilities"])
                self.assertEqual(api.writes, [])

    def test_new_external_channel_field_is_a_snapshot_conflict(self) -> None:
        holder: dict[str, FakeNewApi] = {}

        def add_external_field() -> None:
            holder["api"].channel["group"] = "externally-added"

        service, api, temp = self.make_service(
            detector=FakeDetector(during_detect=add_external_field)
        )
        holder["api"] = api
        self.addCleanup(temp.cleanup)

        report = service.run()

        self.assertEqual(report["application"]["status"], "conflict")
        self.assertEqual(report["application"]["changes"][0]["fields"], ["group"])
        self.assertEqual(api.writes, [])

    def test_rollback_keeps_external_fields_and_records_conflicts(self) -> None:
        service, api, temp = self.make_service(detector=FakeDetector())
        self.addCleanup(temp.cleanup)
        report = service.run()
        change_id = report["application"]["changes"][0]["change_id"]
        api.channel["name"] = "renamed-externally"

        result = service.rollback(change_id)

        self.assertEqual(result["status"], "rolled_back")
        self.assertEqual(api.channel["name"], "renamed-externally")
        self.assertEqual(api.writes[-1], {"id": 21, "priority": 7})

    def test_external_change_during_detection_is_a_conflict_and_is_not_overwritten(
        self,
    ) -> None:
        holder: dict[str, FakeNewApi] = {}

        def change_priority() -> None:
            holder["api"].channel["priority"] = 9

        detector = FakeDetector(during_detect=change_priority)
        service, api, temp = self.make_service(detector=detector)
        holder["api"] = api
        self.addCleanup(temp.cleanup)

        report = service.run()

        self.assertEqual(report["application"]["status"], "conflict")
        self.assertEqual(api.writes, [])
        self.assertEqual(api.channel["priority"], 9)

    def test_rollback_refuses_when_current_value_no_longer_matches_tool_write(
        self,
    ) -> None:
        service, api, temp = self.make_service(detector=FakeDetector())
        self.addCleanup(temp.cleanup)
        report = service.run()
        change_id = report["application"]["changes"][0]["change_id"]

        api.channel["priority"] = 121
        rollback = service.rollback(change_id)

        self.assertEqual(rollback["status"], "conflict")
        self.assertEqual(rollback["fields"], ["priority"])
        self.assertEqual(api.channel["priority"], 121)
        self.assertEqual(len(api.writes), 1)

    def test_rollback_reports_when_a_protected_field_changes_during_write(self) -> None:
        service, api, temp = self.make_service(
            detector=FakeDetector(),
            api_class=RollbackMutatesProtectedFieldNewApi,
        )
        self.addCleanup(temp.cleanup)
        report = service.run()
        change_id = report["application"]["changes"][0]["change_id"]

        rollback = service.rollback(change_id)

        self.assertEqual(rollback["status"], "verification_failed")
        self.assertEqual(rollback["fields"], ["protected:status"])
        change = service.store.get_change(change_id)
        self.assertIsNotNone(change)
        self.assertIsNone(change["rolled_back_at"])

    def test_application_reports_a_write_exception_in_its_top_level_status(
        self,
    ) -> None:
        service, _, temp = self.make_service(
            detector=FakeDetector(),
            api_class=FailingWriteNewApi,
        )
        self.addCleanup(temp.cleanup)

        report = service.run()

        self.assertEqual(report["application"]["status"], "failed")
        self.assertEqual(report["application"]["changes"][0]["status"], "write_failed")

    def test_application_records_a_failed_post_write_readback(self) -> None:
        service, _, temp = self.make_service(
            detector=FakeDetector(),
            api_class=FailedPostWriteReadbackNewApi,
        )
        self.addCleanup(temp.cleanup)

        report = service.run()

        self.assertEqual(report["application"]["status"], "failed")
        change = report["application"]["changes"][0]
        self.assertEqual(change["status"], "verification_failed")
        self.assertEqual(change["fields"], ["readback"])
        self.assertIsNotNone(service.store.get_change(change["change_id"]))

    def test_overlapping_run_is_rejected_by_the_process_lock(self) -> None:
        holder: dict[str, Any] = {}
        nested: list[str] = []

        def start_overlapping_run() -> None:
            try:
                holder["service"].run()
            except RuntimeError as exc:
                nested.append(str(exc))

        detector = FakeDetector(during_detect=start_overlapping_run)
        service, api, temp = self.make_service(detector=detector)
        holder["service"] = service
        self.addCleanup(temp.cleanup)

        service.run()

        self.assertEqual(nested, ["another lmdetect run is active"])
        self.assertEqual(len(api.writes), 1)


if __name__ == "__main__":
    unittest.main()
