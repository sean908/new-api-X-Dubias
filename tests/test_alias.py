from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from lmdetect.service import Service


class FakeNewApi:
    def __init__(
        self,
        channel: dict[str, Any],
        *,
        fixed_models_include_alias: bool = True,
    ) -> None:
        self.channel = json.loads(json.dumps(channel))
        self.writes: list[dict[str, Any]] = []
        self.fixed_models_include_alias = fixed_models_include_alias

    def version(self) -> str:
        return "v0.9.2"

    def fixed_model_ids(self, channel_id: int) -> list[str]:
        models = str(self.channel.get("models", "")).split(",")
        return [
            model
            for model in models
            if model
            and (
                self.fixed_models_include_alias
                or "-provider-" not in model
            )
        ]

    def get_channel(self, channel_id: int) -> dict[str, Any]:
        return json.loads(json.dumps(self.channel))

    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        self.writes.append(json.loads(json.dumps(channel)))
        self.channel.update(json.loads(json.dumps(channel)))
        return self.get_channel(int(channel["id"]))


class RestoreMutatesProtectedFieldNewApi(FakeNewApi):
    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        result = super().update_channel(channel)
        if channel.get("models") == "gpt-6.1-sol,other-model":
            self.channel["status"] = 0
        return result


class InvalidMappingReadbackNewApi(FakeNewApi):
    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]:
        result = super().update_channel(channel)
        if "models" in channel:
            self.channel["model_mapping"] = "{"
        return result


class ScoreDetector:
    def __init__(self, score: float) -> None:
        self.score = score

    def reference_model_ids(self) -> list[str]:
        return ["gpt-6.1-sol-ref"]

    def detect(self, **kwargs: Any) -> dict[int, dict[str, Any]]:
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


class AliasTests(unittest.TestCase):
    def make_service(
        self,
        *,
        detector: ScoreDetector,
        channel: dict[str, Any] | None = None,
        confirmed_capabilities: list[str] | None = None,
        provider_name: str | None = "provider-31",
        fixed_models_include_alias: bool = True,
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
                    "confirmed_capabilities": confirmed_capabilities
                    or [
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
                        {
                            "id": 31,
                            "request_model": None,
                            "provider_name": provider_name,
                        }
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
                "id": 31,
                "name": "alias-test",
                "key": "fake-channel-key",
                "status": 1,
                "type": 1,
                "models": "gpt-6.1-sol,other-model",
                "model_mapping": json.dumps({"other-public": "other-upstream"}),
                "priority": 7,
                "weight": 42,
            },
            fixed_models_include_alias=fixed_models_include_alias,
        )
        service = Service.from_paths(
            config_path,
            new_api=api,
            detector=detector,
        )
        return service, api, temp

    def advance_history(
        self,
        service: Service,
        detector: ScoreDetector,
        score: float,
        count: int,
    ) -> None:
        detector.score = score
        for _ in range(count):
            service.run()

    def test_three_low_then_three_high_isolate_and_restore_only_tool_changes(
        self,
    ) -> None:
        detector = ScoreDetector(70)
        service, api, temp = self.make_service(detector=detector)
        self.addCleanup(temp.cleanup)
        self.advance_history(service, detector, 70, 2)
        before_models = api.channel["models"]
        before_mapping = api.channel["model_mapping"]

        low_report = service.run()

        suggestion = low_report["suggestions"][0]
        self.assertTrue(suggestion["isolate"])
        self.assertEqual(low_report["application"]["status"], "applied")
        self.assertEqual(
            set(api.channel["models"].split(",")),
            {"other-model", "gpt-6.1-sol-provider-31"},
        )
        mapping = json.loads(api.channel["model_mapping"])
        self.assertEqual(mapping["gpt-6.1-sol-provider-31"], "gpt-6.1-sol")
        self.assertEqual(mapping["other-public"], "other-upstream")
        self.assertEqual(api.channel["key"], "fake-channel-key")
        self.assertNotIn("fake-channel-key", json.dumps(low_report))
        self.assertEqual(set(api.writes[-1]), {"id", "models", "model_mapping"})

        self.advance_history(service, detector, 96, 2)
        detector.score = 97
        high_report = service.run()

        self.assertTrue(high_report["suggestions"][0]["restore"])
        self.assertEqual(high_report["application"]["status"], "applied")
        self.assertEqual(api.channel["models"], before_models)
        self.assertEqual(api.channel["model_mapping"], before_mapping)
        self.assertEqual(api.channel["priority"], 100)
        self.assertEqual(
            {
                change["kind"]
                for change in high_report["application"]["changes"]
                if change["status"] in {"restored", "applied"}
            },
            {"alias_restore"},
        )

    def test_alias_conflict_and_unknown_billing_are_reported_without_writes(
        self,
    ) -> None:
        conflict_detector = ScoreDetector(70)
        service, api, temp = self.make_service(
            detector=conflict_detector,
            channel={
                "id": 31,
                "name": "conflict",
                "key": "fake-channel-key",
                "status": 1,
                "type": 1,
                "models": "gpt-6.1-sol,other-model,gpt-6.1-sol-provider-31",
                "model_mapping": "{}",
                "priority": 7,
                "weight": 42,
            },
        )
        self.addCleanup(temp.cleanup)
        self.advance_history(service, conflict_detector, 70, 2)
        conflict = service.run()
        self.assertEqual(conflict["application"]["status"], "conflict")
        self.assertEqual(api.writes, [])

        billing_detector = ScoreDetector(70)
        billing_service, billing_api, billing_temp = self.make_service(
            detector=billing_detector,
            confirmed_capabilities=[
                "management_write",
                "management_scope",
                "channel_field_updates",
                "fixed_channel_permission",
                "model_call_permission",
                "alias_routing",
                "alias_visibility",
            ],
        )
        self.addCleanup(billing_temp.cleanup)
        self.advance_history(billing_service, billing_detector, 70, 2)
        blocked = billing_service.run()
        self.assertEqual(blocked["application"]["status"], "blocked")
        self.assertEqual(billing_api.writes, [])

    def test_rollback_refuses_alias_restore_after_external_mapping_change(self) -> None:
        detector = ScoreDetector(70)
        service, api, temp = self.make_service(detector=detector)
        self.addCleanup(temp.cleanup)
        self.advance_history(service, detector, 70, 2)
        report = service.run()
        change_id = report["application"]["changes"][0]["change_id"]

        mapping = json.loads(api.channel["model_mapping"])
        mapping["external-change"] = "external-upstream"
        api.channel["model_mapping"] = json.dumps(mapping)
        rollback = service.rollback(change_id)

        self.assertEqual(rollback["status"], "conflict")
        self.assertEqual(rollback["fields"], ["model_mapping"])
        self.assertEqual(len(api.writes), 1)

    def test_missing_alias_visibility_fails_post_write_verification(self) -> None:
        detector = ScoreDetector(70)
        service, _, temp = self.make_service(
            detector=detector,
            fixed_models_include_alias=False,
        )
        self.addCleanup(temp.cleanup)
        self.advance_history(service, detector, 70, 2)

        report = service.run()

        self.assertEqual(report["application"]["status"], "failed")
        self.assertEqual(
            report["application"]["changes"][0]["fields"],
            ["fixed_channel_visibility"],
        )

    def test_mapping_value_collision_and_unrelated_cycles_block_isolation(self) -> None:
        for mapping in (
            {"other-public": "gpt-6.1-sol-provider-31"},
            {"unrelated-a": "unrelated-b", "unrelated-b": "unrelated-a"},
            {"unrelated": 123},
        ):
            with self.subTest(mapping=mapping):
                detector = ScoreDetector(70)
                service, api, temp = self.make_service(detector=detector)
                self.addCleanup(temp.cleanup)
                api.channel["model_mapping"] = json.dumps(mapping)
                self.advance_history(service, detector, 70, 2)

                report = service.run()

                self.assertIn(report["application"]["status"], {"blocked", "conflict"})
                self.assertEqual(api.writes, [])

    def test_restore_keeps_external_numeric_changes(self) -> None:
        detector = ScoreDetector(70)
        service, api, temp = self.make_service(detector=detector)
        self.addCleanup(temp.cleanup)
        self.advance_history(service, detector, 70, 3)
        self.advance_history(service, detector, 97, 2)
        api.channel["weight"] = 69

        report = service.run()

        self.assertTrue(report["suggestions"][0]["restore"])
        self.assertEqual(api.channel["weight"], 69)
        self.assertEqual(set(api.writes[-1]), {"id", "models", "model_mapping"})

    def test_restore_reports_changes_to_protected_channel_fields(self) -> None:
        detector = ScoreDetector(70)
        service, api, temp = self.make_service(
            detector=detector,
            api_class=RestoreMutatesProtectedFieldNewApi,
        )
        self.addCleanup(temp.cleanup)
        self.advance_history(service, detector, 70, 2)
        service.run()
        self.advance_history(service, detector, 96, 2)
        detector.score = 97

        report = service.run()

        change = next(
            item
            for item in report["application"]["changes"]
            if item["kind"] == "alias_restore"
        )
        self.assertEqual(change["status"], "verification_failed")
        self.assertEqual(change["fields"], ["protected:status"])
        audit = service.store.get_change(change["change_id"])
        self.assertIsNotNone(audit)
        self.assertIsNone(audit["rolled_back_at"])
        self.assertEqual(api.channel["status"], 0)

    def test_invalid_mapping_readback_is_saved_as_a_verification_failure(self) -> None:
        detector = ScoreDetector(70)
        service, _, temp = self.make_service(
            detector=detector,
            api_class=InvalidMappingReadbackNewApi,
        )
        self.addCleanup(temp.cleanup)
        self.advance_history(service, detector, 70, 2)

        report = service.run()

        self.assertEqual(report["application"]["status"], "failed")
        change = report["application"]["changes"][0]
        self.assertEqual(change["status"], "verification_failed")
        self.assertEqual(change["fields"], ["model_mapping"])
        self.assertIsNotNone(service.store.get_change(change["change_id"]))
        self.assertTrue(Path(report["report_path"]).is_file())
        self.assertTrue(Path(report["log_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
