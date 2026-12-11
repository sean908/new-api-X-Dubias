from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any, Callable, Protocol

from .detection import normalize_report
from .proxy import SseTimingProxy


class CommandRunner(Protocol):
    def __call__(
        self,
        command: list[str],
        *,
        env: dict[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]: ...


def run_command(
    command: list[str],
    *,
    env: dict[str, str],
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        stdout, stderr = _terminate_process_group(process, timeout=5)
        raise subprocess.TimeoutExpired(command, timeout) from None
    except BaseException:
        _terminate_process_group(process, timeout=5)
        raise
    return subprocess.CompletedProcess(
        command,
        process.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _terminate_process_group(
    process: subprocess.Popen[str],
    *,
    timeout: float,
) -> tuple[str, str]:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        stdout = stderr = ""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    remaining_stdout, remaining_stderr = process.communicate()
    return stdout + remaining_stdout, stderr + remaining_stderr


class CliDetector:
    def __init__(
        self,
        *,
        base_url: str,
        package: str = "lmfpd@latest",
        timeout: float = 240,
        count: int = 3,
        command_runner: CommandRunner = run_command,
        proxy_factory: Callable[..., Any] = SseTimingProxy,
    ) -> None:
        self.base_url = base_url
        self.package = package
        self.timeout = timeout
        self.count = count
        self.command_runner = command_runner
        self.proxy_factory = proxy_factory
        self._reference_model_ids: tuple[str, ...] | None = None

    def reference_model_ids(self) -> list[str]:
        if self._reference_model_ids is not None:
            return list(self._reference_model_ids)
        script = (
            "const fs=require('node:fs');"
            "const path=require('node:path');"
            "const bin=(process.env.PATH||'').split(path.delimiter).find(x=>x.endsWith('/node_modules/.bin'));"
            "if(!bin) throw new Error('npx package path not found');"
            "const file=path.resolve(bin,'../lmfpd/data/unified_bank.json');"
            "const bank=JSON.parse(fs.readFileSync(file,'utf8'));"
            "process.stdout.write(JSON.stringify(bank.models.map(x=>x.id)));"
        )
        completed = self.command_runner(
            [
                "npx",
                "--yes",
                "--package",
                self.package,
                "--",
                "node",
                "-e",
                script,
            ],
            env=self._base_environment(),
            timeout=self.timeout,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                _redact_error(completed.stderr or "unable to read Detect reference bank")
            )
        try:
            model_ids = json.loads(completed.stdout)
        except (TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Detect reference bank returned invalid JSON") from exc
        if not isinstance(model_ids, list) or any(
            not isinstance(model_id, str) for model_id in model_ids
        ):
            raise RuntimeError("Detect reference bank did not contain model IDs")
        self._reference_model_ids = tuple(model_ids)
        return list(self._reference_model_ids)

    def detect(self, **kwargs: Any) -> dict[int, dict[str, Any]]:
        channels = kwargs.get("channels")
        output_dir = kwargs.get("output_dir")
        reference_model_id = kwargs.get("reference_model_id")
        model_api_key = kwargs.get("model_api_key")
        if not isinstance(channels, list) or not isinstance(output_dir, Path):
            raise ValueError("channels and output_dir are required")
        if not isinstance(model_api_key, str) or not model_api_key:
            raise ValueError("model_api_key is required")
        output_dir.mkdir(parents=True, exist_ok=True)
        challenge_path: Path | None = None
        results: dict[int, dict[str, Any]] = {}
        interrupted = False
        for channel in channels:
            channel_id = int(channel["id"])
            if interrupted:
                results[channel_id] = {
                    "channel_id": channel_id,
                    "status": "not_run",
                    "target_probability": None,
                    "valid_samples": 0,
                    "error": "detection stopped after interruption",
                    "detector_version": self.package,
                }
                continue
            if results and challenge_path is None:
                results[channel_id] = {
                    "channel_id": channel_id,
                    "status": "not_run",
                    "target_probability": None,
                    "valid_samples": 0,
                    "error": "shared challenge bank unavailable; channel not run",
                    "detector_version": self.package,
                }
                continue
            request_model = str(channel["request_model"])
            api = str(channel.get("api", "responses"))
            raw_path = output_dir / f"channel-{channel_id}.json"
            command = self._command(
                proxy_url="",
                request_model=request_model,
                api=api,
                report_path=raw_path,
                challenge_path=challenge_path,
            )
            env = self._base_environment()
            env["FPD_NO_UPDATE_CHECK"] = "1"
            env["API_KEY"] = f"{model_api_key}-{channel_id}"
            env["BASE_URL"] = str(self.base_url).rstrip("/")
            env["MODEL"] = request_model
            env.pop("NEW_API_ADMIN_TOKEN", None)
            try:
                with self.proxy_factory(
                    base_url=self.base_url,
                    model_api_key=model_api_key,
                    channel_id=channel_id,
                    timeout=self.timeout,
                ) as proxy:
                    command[command.index("-b") + 1] = proxy.base_url
                    completed = self.command_runner(
                        command,
                        env=env,
                        timeout=self.timeout,
                    )
                    timing_records = proxy.records()
            except KeyboardInterrupt:
                interrupted = True
                results[channel_id] = {
                    "channel_id": channel_id,
                    "status": "interrupted",
                    "target_probability": None,
                    "valid_samples": 0,
                    "error": "detector process interrupted",
                    "detector_version": self.package,
                }
                continue
            except subprocess.TimeoutExpired:
                results[channel_id] = {
                    "channel_id": channel_id,
                    "status": "timeout",
                    "target_probability": None,
                    "valid_samples": 0,
                    "error": "detector process timed out",
                    "detector_version": self.package,
                }
                continue
            except Exception as exc:
                results[channel_id] = {
                    "channel_id": channel_id,
                    "status": "failed",
                    "target_probability": None,
                    "valid_samples": 0,
                    "error": _redact_error(str(exc)),
                    "detector_version": self.package,
                }
                continue
            try:
                report = json.loads(raw_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                try:
                    report = json.loads(completed.stdout)
                except (TypeError, json.JSONDecodeError):
                    results[channel_id] = {
                        "channel_id": channel_id,
                        "status": "failed",
                        "target_probability": None,
                        "valid_samples": 0,
                        "error": _redact_error(
                            (completed.stderr or completed.stdout or "invalid detector report")[
                                -500:
                            ]
                        ),
                        "detector_version": self.package,
                    }
                    continue
            if not isinstance(report, dict):
                results[channel_id] = {
                    "channel_id": channel_id,
                    "status": "failed",
                    "target_probability": None,
                    "valid_samples": 0,
                    "error": "detector report is not an object",
                    "detector_version": self.package,
                }
                continue
            timing_records = self._associate_timings(timing_records, report)
            if challenge_path is None:
                challenge_path = self._save_challenges(report, output_dir)
            observation = normalize_report(
                report,
                channel_id=channel_id,
                request_model=request_model,
                target_model=(
                    kwargs.get("target_model")
                    if isinstance(kwargs.get("target_model"), str)
                    else request_model
                ),
                api=api,
                reference_model_id=(
                    reference_model_id
                    if isinstance(reference_model_id, str)
                    else None
                ),
                detector_version=self.package,
                timing_records=timing_records,
            )
            for sample in observation["samples"]:
                sample["channel_id"] = channel_id
                sample["target_model"] = kwargs.get("target_model")
                sample["request_model"] = request_model
                sample["api"] = api
                if sample.get("error") is None and sample.get("state") not in {
                    "complete",
                    "truncated",
                }:
                    sample["error"] = "sample did not complete successfully"
            observation["raw_report_path"] = str(raw_path)
            if completed.returncode != 0:
                observation["status"] = "failed"
                observation["target_probability"] = None
                observation["error"] = (
                    f"detector exited with status {completed.returncode}"
                )
                observation["detector_exit_code"] = completed.returncode
            results[channel_id] = observation
        return results

    @staticmethod
    def _base_environment() -> dict[str, str]:
        env = {
            key: value
            for key in (
                "PATH",
                "HOME",
                "TMPDIR",
                "TEMP",
                "TMP",
                "LANG",
                "LC_ALL",
                "SystemRoot",
                "APPDATA",
                "npm_config_cache",
                "NPM_CONFIG_CACHE",
            )
            if (value := os.environ.get(key)) is not None
        }
        env["FPD_NO_UPDATE_CHECK"] = "1"
        return env

    def _command(
        self,
        *,
        proxy_url: str,
        request_model: str,
        api: str,
        report_path: Path,
        challenge_path: Path | None,
    ) -> list[str]:
        command = [
            "npx",
            "--yes",
            self.package,
            "-b",
            proxy_url,
            "-k",
            "lmdetect-proxy",
            "-m",
            request_model,
            "-a",
            api,
            "--count",
            str(self.count),
            "-p",
            "1",
            "-n",
            "1",
            "-s",
            "--timeout",
            str(self.timeout),
            "--json",
            "--no-update-check",
            "--output",
            str(report_path),
        ]
        if challenge_path is not None:
            command.extend(["--challenges", str(challenge_path)])
        return command

    def _save_challenges(
        self,
        report: dict[str, Any],
        output_dir: Path,
    ) -> Path | None:
        challenges = report.get("challenges")
        if not isinstance(challenges, list):
            rounds = report.get("rounds")
            if isinstance(rounds, list) and rounds and isinstance(rounds[0], dict):
                challenges = rounds[0].get("challenges")
        if not isinstance(challenges, list) or len(challenges) != self.count:
            return None
        path = output_dir / "challenges.json"
        path.write_text(
            json.dumps(challenges, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @staticmethod
    def _associate_timings(
        records: list[dict[str, Any]],
        report: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if all("started_at_ms" not in record for record in records):
            return records
        available = [dict(item) for item in records]
        associated: list[dict[str, Any]] = []
        sample_index = 0
        rounds = report.get("rounds")
        if not isinstance(rounds, list):
            return []
        for round_value in rounds:
            if not isinstance(round_value, dict):
                continue
            samples = round_value.get("samples")
            if not isinstance(samples, list):
                continue
            for sample in samples:
                if not isinstance(sample, dict):
                    continue
                sample_index += 1
                start = sample.get("startedAt")
                end = sample.get("finishedAt")
                if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                    continue
                matches = [
                    (index, record)
                    for index, record in enumerate(available)
                    if start <= record.get("started_at_ms", -1) <= end
                ]
                if not matches:
                    continue
                successful = [
                    (index, record)
                    for index, record in matches
                    if 200 <= record.get("status", 200) < 300
                    and not record.get("error")
                ]
                if sample.get("state") == "complete" and not successful:
                    continue
                match_index, _ = (successful or matches)[-1]
                record = available.pop(match_index)
                record["request_index"] = sample_index
                associated.append(record)
        return associated


def _redact_error(value: str) -> str:
    redacted = value
    for marker in ("sk-", "Bearer "):
        if marker == "Bearer ":
            continue
        index = redacted.find(marker)
        while index >= 0:
            end = index + len(marker)
            while end < len(redacted) and not redacted[end].isspace():
                end += 1
            redacted = f"{redacted[:index]}{marker}[REDACTED]{redacted[end:]}"
            index = redacted.find(marker, index + len(marker) + 10)
    return redacted[-500:]
