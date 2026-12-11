from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

from lmdetect import __version__
from lmdetect.newapi import HttpNewApi


class VersionTests(unittest.TestCase):
    def test_new_api_user_agent_uses_package_version(self) -> None:
        calls: list[dict[str, str]] = []
        project_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
        with project_path.open("rb") as handle:
            project = tomllib.load(handle)

        self.assertEqual(project["project"]["dynamic"], ["version"])
        self.assertEqual(
            project["tool"]["setuptools"]["dynamic"]["version"]["attr"],
            "lmdetect._version.__version__",
        )

        def transport(
            method: str,
            url: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
        ) -> tuple[int, dict[str, str], bytes]:
            del method, url, body, timeout
            calls.append(headers)
            return (
                200,
                {"Content-Type": "application/json"},
                b'{"success": true, "data": {"version": "v0.9.2"}}',
            )

        HttpNewApi(
            base_url="https://newapi.example",
            model_api_key="",
            admin_access_token="",
            transport=transport,
        ).version()

        self.assertEqual(calls[0]["User-Agent"], f"lmdetect/{__version__}")


if __name__ == "__main__":
    unittest.main()
