from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lmdetect.config import AppConfig, ConfigError, read_dotenv


class DotenvTests(unittest.TestCase):
    def test_dotenv_is_data_not_shell_and_does_not_expand_or_execute(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "executed"
            path = root / ".env"
            path.write_text(
                f"LITERAL={marker.as_posix()};touch {marker.as_posix()}\n"
                "QUOTED=\"a # b\"\n"
                "SINGLE='$(never-run)'\n",
                encoding="utf-8",
            )

            values = read_dotenv(path)

            self.assertIn(f";touch {marker.as_posix()}", values["LITERAL"])
            self.assertEqual(values["QUOTED"], "a # b")
            self.assertEqual(values["SINGLE"], "$(never-run)")
            self.assertFalse(marker.exists())

    def test_invalid_dotenv_line_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text("NOT_AN_ASSIGNMENT\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                read_dotenv(path)

    def test_env_file_is_resolved_from_project_root_not_config_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_dir = root / "config"
            config_dir.mkdir()
            config_path = config_dir / "settings.json"
            config_path.write_text(
                """
                {
                  "mode": "dry_run",
                  "env_file": ".env",
                  "new_api": {
                    "base_url_env": "BASE_URL",
                    "model_api_key_env": "NEW_API_MODEL_API_KEY",
                    "admin_access_token_env": "NEW_API_ADMIN_TOKEN"
                  },
                  "target_model": "gpt-6.1-sol",
                  "reference_model_id": null,
                  "channels": [
                    {"id": 1, "request_model": null, "provider_name": null}
                  ]
                }
                """,
                encoding="utf-8",
            )
            (root / ".env").write_text(
                "BASE_URL=https://newapi.example\n"
                f"NEW_API_MODEL_API_KEY={'fake-model-key'}\n"
                f"NEW_API_ADMIN_TOKEN={'fake-admin-token'}\n",
                encoding="utf-8",
            )

            config = AppConfig.load(config_path)
            credentials = config.credentials()

            self.assertEqual(config.project_root, root.resolve())
            self.assertEqual(credentials.base_url, "https://newapi.example")

    def test_priority_layers_default_and_configured_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_path = root / "config.json"
            config_path.write_text(
                """
                {
                  "mode": "dry_run",
                  "target_model": "gpt-6.1-sol",
                  "priority": {"high": 87, "observe": 43},
                  "new_api": {},
                  "channels": [{"id": 1}]
                }
                """,
                encoding="utf-8",
            )
            config = AppConfig.load(config_path)
            self.assertEqual((config.high_priority, config.observe_priority), (87, 43))

            config_path.write_text(
                '{"target_model":"gpt-6.1-sol","new_api":{},"channels":[{"id":1}]}',
                encoding="utf-8",
            )
            config = AppConfig.load(config_path)
            self.assertEqual((config.high_priority, config.observe_priority), (100, 50))


if __name__ == "__main__":
    unittest.main()
