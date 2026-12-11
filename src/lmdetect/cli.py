from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from .config import AppConfig, ConfigError
from .detector import CliDetector
from .newapi import HttpNewApi, NewApiError
from .service import Service


ServiceFactory = Callable[[Path, Path | None, str | None], Service]


def build_service(
    config_path: Path,
    env_file: Path | None,
    mode: str | None,
) -> Service:
    config = AppConfig.load(config_path).with_mode(mode)
    credentials = config.credentials(env_file)
    raw = config.raw
    detector_config = raw.get("detector", {})
    if not isinstance(detector_config, dict):
        detector_config = {}
    new_api = HttpNewApi(
        base_url=credentials.base_url,
        model_api_key=credentials.model_api_key,
        admin_access_token=credentials.admin_access_token,
        timeout=float(raw.get("http_timeout_seconds", 20)),
    )
    detector = CliDetector(
        base_url=credentials.base_url,
        package=str(detector_config.get("package", "lmfpd@latest")),
        timeout=float(detector_config.get("timeout_seconds", 240)),
        count=int(detector_config.get("count", 3)),
    )
    return Service(config, credentials, new_api, detector)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lmdetect")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/lm-detect-new-api.json"),
    )
    parser.add_argument("--env-file", type=Path)
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--json", action="store_true")

    run = subparsers.add_parser("run")
    run.add_argument("--json", action="store_true")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--dry-run", action="store_true")

    replay = subparsers.add_parser("replay")
    replay.add_argument("report", type=Path)
    replay.add_argument("--json", action="store_true")

    rollback = subparsers.add_parser("rollback")
    rollback.add_argument("change_id")
    rollback.add_argument("--json", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    service_factory: ServiceFactory = build_service,
) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    mode: str | None = None
    if args.command == "run":
        if args.apply:
            mode = "apply"
        elif args.dry_run:
            mode = "dry_run"
    try:
        service = service_factory(args.config, args.env_file, mode)
        if args.command == "preflight":
            result = service.preflight()
        elif args.command == "run":
            result = service.run()
        elif args.command == "replay":
            result = service.replay(args.report)
        else:
            result = service.rollback(args.change_id)
    except (ConfigError, NewApiError, OSError, RuntimeError, ValueError) as exc:
        print(f"lmdetect: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        print(_human_result(args.command, result))
    return 0


def _human_result(command: str, result: dict[str, Any]) -> str:
    if command == "preflight":
        return (
            f"New API {result.get('version', 'unknown')}: "
            f"application {'allowed' if result.get('application_allowed') else 'blocked'}; "
            f"channels {', '.join(str(item['id']) for item in result.get('channels', []))}"
        )
    if command == "rollback":
        return (
            f"rollback {result.get('change_id')}: {result.get('status')}"
        )
    return (
        f"{result.get('run_id')}: {result.get('application', {}).get('status')}; "
        f"report {result.get('report_path')}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
