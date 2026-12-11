from __future__ import annotations

import json
import signal
import threading
import uuid
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime, timezone
from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from pathlib import Path
from typing import Any, Iterator, Protocol

from .config import (
    AppConfig,
    ConfigError,
    Credentials,
    mapping_chain,
    parse_json_object,
    split_models,
)
from .policy import evaluate_policy
from .storage import HistoryStore


BLOCKING_CAPABILITIES = {
    "management_read",
    "management_write",
    "management_scope",
    "channel_field_updates",
    "channel_model_fields",
    "alias_routing",
    "alias_visibility",
    "alias_billing",
    "fixed_channel_permission",
    "model_call_permission",
    "reference_model",
}
ALIAS_ACTION_CAPABILITIES = {
    "channel_model_fields",
    "channel_field_updates",
    "channel_model_mapping",
    "alias_routing",
    "alias_visibility",
    "alias_billing",
    "reference_model",
    "provider_name",
    "alias_name_conflicts",
}


class NewApiPort(Protocol):
    def version(self) -> str: ...

    def fixed_model_ids(self, channel_id: int) -> list[str]: ...

    def get_channel(self, channel_id: int) -> dict[str, Any]: ...

    def update_channel(self, channel: dict[str, Any]) -> dict[str, Any]: ...


class DetectorPort(Protocol):
    def reference_model_ids(self) -> list[str]: ...

    def detect(self, **kwargs: Any) -> dict[int, dict[str, Any]]: ...


class Service:
    """Application interface used by the CLI and tests."""

    def __init__(
        self,
        config: AppConfig,
        credentials: Credentials,
        new_api: NewApiPort,
        detector: DetectorPort,
    ) -> None:
        self.config = config
        self.credentials = credentials
        self.new_api = new_api
        self.detector = detector
        self.root = config.project_root
        self.report_dir = self.root / "reports"
        self.log_dir = self.root / "logs"
        self.store = HistoryStore(self.root / "data" / "lmdetect.sqlite3")
        self.lock_path = self.root / "data" / "lmdetect.lock"

    @classmethod
    def from_paths(
        cls,
        config_path: str | Path,
        env_path: str | Path | None = None,
        *,
        new_api: NewApiPort,
        detector: DetectorPort,
        mode: str | None = None,
    ) -> Service:
        config = AppConfig.load(Path(config_path)).with_mode(mode)
        credentials = config.credentials(Path(env_path) if env_path is not None else None)
        return cls(config, credentials, new_api, detector)

    def preflight(self) -> dict[str, Any]:
        report, _ = self._build_preflight()
        return report

    def _build_preflight(
        self,
    ) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
        version = self.new_api.version()
        reference_model_ids: set[str] = set()
        reference_model_error: str | None = None
        try:
            reference_model_ids = set(self.detector.reference_model_ids())
        except Exception as exc:
            reference_model_error = str(exc)
        channel_views: list[dict[str, Any]] = []
        channel_snapshots: dict[int, dict[str, Any]] = {}
        read_ok = True
        model_fields_ok = True
        mapping_ok = True
        fixed_visibility: list[str] = []
        alias_names = [
            f"{channel.request_model or self.config.target_model}-{channel.provider_name}"
            for channel in self.config.channels
            if channel.provider_name
        ]
        duplicate_aliases = {
            name for name in alias_names if alias_names.count(name) > 1
        }
        for channel_config in self.config.channels:
            channel_error: str | None = None
            try:
                channel = self.new_api.get_channel(channel_config.id)
                channel_snapshots[channel_config.id] = deepcopy(channel)
            except Exception as exc:
                channel = {}
                channel_error = str(exc)
                read_ok = False
                model_fields_ok = False
            if channel_error is None and (
                "models" not in channel or "model_mapping" not in channel
            ):
                model_fields_ok = False
            original_request_model = (
                channel_config.request_model or self.config.target_model
            )
            models = split_models(channel.get("models"))
            mapping_error: str | None = None
            if channel_error is None:
                try:
                    mapping = parse_json_object(
                        channel.get("model_mapping"), "model_mapping"
                    )
                except ConfigError as exc:
                    mapping = {}
                    mapping_error = str(exc)
            else:
                mapping = {}
            alias = (
                f"{original_request_model}-{channel_config.provider_name}"
                if channel_config.provider_name
                else None
            )
            isolated = bool(
                alias
                and original_request_model not in models
                and alias in models
            )
            request_model = alias if isolated and alias else original_request_model
            chain = mapping_chain(request_model, mapping)
            fixed_error: str | None = None
            try:
                fixed_models = self.new_api.fixed_model_ids(channel_config.id)
            except Exception as exc:
                fixed_models = []
                fixed_error = str(exc)
            if channel_error is not None or fixed_error is not None:
                target_status = "unknown"
            elif request_model not in models:
                target_status = "unsupported"
            elif not fixed_models:
                target_status = "unknown"
            elif request_model not in fixed_models:
                target_status = "unsupported"
            else:
                target_status = "supported"
            all_mapping_chains = [
                mapping_chain(key, mapping)
                for key in mapping
                if isinstance(key, str)
            ]
            invalid_mapping_chain = any(
                marker in path[-1]
                for path in all_mapping_chains
                for marker in ("[cycle]", "[invalid mapping]")
            )
            if (
                channel_error is not None
                or mapping_error is not None
                or "[" in chain[-1]
                or invalid_mapping_chain
            ):
                mapping_status = "unsupported"
                mapping_ok = False
            elif len(chain) > 1:
                mapping_status = "supported"
            else:
                mapping_status = "supported"
            fixed_visibility.append(target_status)
            alias_conflict = bool(
                alias
                and not isolated
                and (
                    alias in models
                    or alias in mapping
                    or alias in mapping.values()
                    or alias in duplicate_aliases
                )
            )
            provider_status = (
                "unsupported"
                if not channel_config.provider_name
                else "supported"
            )
            channel_views.append(
                {
                    "id": channel_config.id,
                    "name": channel.get("name"),
                    "priority": channel.get("priority", 0),
                    "weight": channel.get("weight", 0),
                    "status": channel.get("status", 1),
                    "type": channel.get("type", 0),
                    "models": models,
                    "fixed_models": fixed_models,
                    "model_mapping": mapping,
                    "target_model": self.config.target_model,
                    "original_request_model": original_request_model,
                    "request_model": request_model,
                    "isolated": isolated,
                    "isolated_alias": alias if isolated else None,
                    "mapping_chain": chain,
                    "final_upstream_model": chain[-1],
                    "provider_name": channel_config.provider_name,
                    "isolation_alias": alias,
                    "api": channel_config.api,
                    "checks": [
                        {
                            "name": "management_read",
                            "status": "unsupported" if channel_error else "supported",
                            "detail": channel_error,
                        },
                        {"name": "target_visibility", "status": target_status},
                        {
                            "name": "model_mapping",
                            "status": mapping_status,
                            "detail": mapping_error,
                        },
                        {
                            "name": "fixed_channel_model_list",
                            "status": (
                                "unknown"
                                if fixed_error or not fixed_models
                                else "supported"
                            ),
                            "detail": fixed_error,
                        },
                        {
                            "name": "provider_name",
                            "status": provider_status,
                        },
                        {
                            "name": "alias_name_conflict",
                            "status": "unsupported" if alias_conflict else "supported",
                        },
                    ],
                }
            )
        confirmed = set(self.config.raw.get("confirmed_capabilities", []))
        reference_status = "unknown"
        if self.config.reference_model_id and not reference_model_error:
            reference_status = (
                "supported"
                if self.config.reference_model_id in reference_model_ids
                else "unsupported"
            )
        fixed_confirmed = "fixed_channel_permission" in confirmed
        if not fixed_confirmed:
            fixed_status = "unknown"
        elif any(status == "unsupported" for status in fixed_visibility):
            fixed_status = "unsupported"
        elif any(status == "unknown" for status in fixed_visibility):
            fixed_status = "unknown"
        else:
            fixed_status = "supported"
        provider_ok = all(channel.provider_name for channel in self.config.channels)
        alias_conflict_found = bool(duplicate_aliases) or any(
            check["name"] == "alias_name_conflict" and check["status"] == "unsupported"
            for channel in channel_views
            for check in channel["checks"]
        )
        capabilities = [
            {"name": "new_api_version", "status": "supported", "detail": version},
            {
                "name": "management_read",
                "status": "supported" if read_ok else "unsupported",
            },
            {
                "name": "management_write",
                "status": "supported" if "management_write" in confirmed else "unknown",
            },
            {
                "name": "management_scope",
                "status": "supported"
                if "management_scope" in confirmed
                else "unknown",
            },
            {
                "name": "channel_field_updates",
                "status": "supported"
                if "channel_field_updates" in confirmed
                else "unknown",
            },
            {
                "name": "channel_model_fields",
                "status": "supported"
                if model_fields_ok
                else "unsupported",
            },
            {
                "name": "channel_model_mapping",
                "status": "supported" if mapping_ok else "unsupported",
            },
            {
                "name": "provider_name",
                "status": "supported" if provider_ok else "unsupported",
            },
            {
                "name": "alias_name_conflicts",
                "status": "unsupported" if alias_conflict_found else "supported",
            },
            {
                "name": "alias_routing",
                "status": "supported"
                if "alias_routing" in confirmed
                else "unknown",
            },
            {
                "name": "alias_visibility",
                "status": "supported"
                if "alias_visibility" in confirmed
                else "unknown",
            },
            {
                "name": "model_key_user",
                "status": fixed_status,
            },
            {
                "name": "fixed_channel_permission",
                "status": fixed_status,
            },
            {
                "name": "model_call_permission",
                "status": "supported"
                if "model_call_permission" in confirmed
                else "unknown",
            },
            {
                "name": "reference_model",
                "status": reference_status,
                "detail": reference_model_error,
            },
            {
                "name": "alias_billing",
                "status": "supported" if "alias_billing" in confirmed else "unknown",
            },
        ]
        blocking = [
            item["name"]
            for item in capabilities
            if item["name"] in BLOCKING_CAPABILITIES
            and item["status"] != "supported"
        ]
        report = {
            "schema": "lmdetect-preflight-v1",
            "version": version,
            "target_model": self.config.target_model,
            "reference_model_id": self.config.reference_model_id,
            "capabilities": capabilities,
            "blocking_capabilities": blocking,
            "application_allowed": not blocking,
            "alias_action_blockers": [
                item["name"]
                for item in capabilities
                if item["name"] in ALIAS_ACTION_CAPABILITIES
                and item["status"] != "supported"
            ],
            "channels": channel_views,
        }
        return (
            _redact_report(
                report,
                [self.credentials.model_api_key, self.credentials.admin_access_token],
            ),
            channel_snapshots,
        )

    def run(self) -> dict[str, Any]:
        with self._exclusive_lock():
            run_id = _new_run_id()
            created_at = _now()
            interrupted = False
            try:
                with _termination_as_interrupt():
                    preflight, channel_snapshots = self._build_preflight()
            except KeyboardInterrupt:
                interrupted = True
                preflight = _interrupted_preflight(self.config)
                channel_snapshots = {}
            channel_map = {int(item["id"]): item for item in preflight["channels"]}
            history = {
                channel_id: self.store.history(channel_id, self.config.target_model)
                for channel_id in channel_map
            }
            raw_output = self.report_dir / "raw" / run_id
            raw_output.mkdir(parents=True, exist_ok=True)
            if interrupted:
                detected = {
                    int(channel["id"]): {
                        "channel_id": int(channel["id"]),
                        "status": "interrupted",
                        "target_probability": None,
                        "valid_samples": 0,
                        "error": "run interrupted during preflight",
                    }
                    for channel in preflight["channels"]
                }
            else:
                try:
                    with _termination_as_interrupt():
                        detected = self.detector.detect(
                            target_model=self.config.target_model,
                            reference_model_id=self.config.reference_model_id,
                            channels=preflight["channels"],
                            output_dir=raw_output,
                            model_api_key=self.credentials.model_api_key,
                        )
                except KeyboardInterrupt:
                    interrupted = True
                    detected = {
                        int(channel["id"]): {
                            "channel_id": int(channel["id"]),
                            "status": "interrupted",
                            "target_probability": None,
                            "valid_samples": 0,
                            "error": "detection interrupted",
                        }
                        for channel in preflight["channels"]
                    }
            interrupted = interrupted or any(
                isinstance(result, dict) and result.get("status") == "interrupted"
                for result in detected.values()
            )
            observations: list[dict[str, Any]] = []
            for channel_id, channel in channel_map.items():
                observation = dict(detected.get(channel_id, {}))
                observation.setdefault("channel_id", channel_id)
                observation.setdefault("status", "unscored")
                observation.setdefault("target_probability", None)
                observation["target_model"] = self.config.target_model
                observation["request_model"] = channel["request_model"]
                observation["mapping_chain"] = channel["mapping_chain"]
                observation["final_upstream_model"] = channel["final_upstream_model"]
                observation["reference_model_id"] = self.config.reference_model_id
                observation["provider_name"] = channel.get("provider_name")
                observations.append(observation)
            channels_for_policy = {
                channel_id: _channel_policy_view(channel)
                for channel_id, channel in channel_map.items()
            }
            policy = evaluate_policy(
                observations,
                history=history,
                channels=channels_for_policy,
                low=float(self.config.raw.get("low_confidence", 88)),
                high=float(self.config.raw.get("high_confidence", 95)),
                high_priority=self.config.high_priority,
                observe_priority=self.config.observe_priority,
            )
            self.store.record_observations(
                run_id=run_id,
                target_model=self.config.target_model,
                observed_at=created_at,
                observations=_redact_report(
                    policy["observations"],
                    [
                        self.credentials.model_api_key,
                        self.credentials.admin_access_token,
                    ],
                ),
            )
            application = self._apply_or_report(
                run_id=run_id,
                created_at=created_at,
                preflight=preflight,
                channels=channel_map,
                channel_snapshots=channel_snapshots,
                interrupted=interrupted,
                suggestions=policy["suggestions"],
            )
            report = {
                "schema": "lmdetect-run-v1",
                "run_id": run_id,
                "created_at": created_at,
                "replay": False,
                "mode": self.config.mode,
                "target_model": self.config.target_model,
                "reference_model_id": self.config.reference_model_id,
                "preflight": preflight,
                "channels": list(channel_map.values()),
                "observations": policy["observations"],
                "suggestions": policy["suggestions"],
                "application": application,
            }
            report = _redact_report(
                report,
                [self.credentials.model_api_key, self.credentials.admin_access_token],
            )
            report_path = self.report_dir / f"{run_id}.json"
            log_path = self.log_dir / f"{run_id}.jsonl"
            report["report_path"] = str(report_path)
            report["log_path"] = str(log_path)
            _write_report(report_path, report)
            _write_log(
                log_path,
                [
                    {
                        "event": "preflight_complete",
                        "version": preflight["version"],
                        "application_allowed": preflight["application_allowed"],
                        "blocking_capabilities": preflight["blocking_capabilities"],
                    },
                    *[
                        {
                            "event": "channel_result",
                            "channel_id": item["channel_id"],
                            "status": item["status"],
                            "classification": item["classification"],
                            "target_probability": item.get("target_probability"),
                            "valid_samples": item.get("valid_samples", 0),
                        }
                        for item in policy["observations"]
                    ],
                    {
                        "event": "application_complete",
                        "status": application["status"],
                        "changes": [
                            {
                                "channel_id": item.get("channel_id"),
                                "kind": item.get("kind"),
                                "status": item.get("status"),
                                "change_id": item.get("change_id"),
                            }
                            for item in application.get("changes", [])
                        ],
                    },
                    {
                        "event": "run_complete",
                        "run_id": run_id,
                        "status": application["status"],
                    }
                ],
                [self.credentials.model_api_key, self.credentials.admin_access_token],
            )
            return report

    def replay(self, report_path: str | Path) -> dict[str, Any]:
        source = json.loads(Path(report_path).read_text(encoding="utf-8"))
        if source.get("schema") != "lmdetect-run-v1":
            raise ValueError("replay input is not an lmdetect-run-v1 report")
        run_id = _new_run_id(prefix="replay")
        created_at = _now()
        channels = {
            int(item["id"]): item for item in source.get("channels", [])
        }
        history = {
            channel_id: self.store.history(
                channel_id,
                self.config.target_model,
                exclude_run_id=str(source.get("run_id", "")),
            )
            for channel_id in channels
        }
        policy = evaluate_policy(
            list(source.get("observations", [])),
            history=history,
            channels={
                channel_id: _channel_policy_view(channel)
                for channel_id, channel in channels.items()
            },
            low=float(self.config.raw.get("low_confidence", 88)),
            high=float(self.config.raw.get("high_confidence", 95)),
            high_priority=self.config.high_priority,
            observe_priority=self.config.observe_priority,
        )
        report = {
            **source,
            "run_id": run_id,
            "created_at": created_at,
            "replay": True,
            "source_run_id": source.get("run_id"),
            "observations": policy["observations"],
            "suggestions": policy["suggestions"],
            "application": {"status": "replay_only", "changes": []},
        }
        report_path_out = self.report_dir / f"{run_id}.json"
        log_path = self.log_dir / f"{run_id}.jsonl"
        report["report_path"] = str(report_path_out)
        report["log_path"] = str(log_path)
        _write_report(report_path_out, report)
        _write_log(
            log_path,
            [{"event": "replay_complete", "run_id": run_id}],
            [self.credentials.model_api_key, self.credentials.admin_access_token],
        )
        return report

    def rollback(self, change_id: str) -> dict[str, Any]:
        with self._exclusive_lock():
            change = self.store.get_change(change_id)
            if change is None:
                return {"status": "not_found", "change_id": change_id}
            if change.get("rolled_back_at"):
                return {
                    "status": "already_rolled_back",
                    "change_id": change_id,
                }
            channel = self.new_api.get_channel(int(change["channel_id"]))
            before = change["before"]
            after = change["after"]
            mismatches = [
                field
                for field, value in after.items()
                if channel.get(field) != value
            ]
            if mismatches:
                return {
                    "status": "conflict",
                    "change_id": change_id,
                    "channel_id": change["channel_id"],
                    "fields": mismatches,
                }
            patched = {"id": int(change["channel_id"]), **before}
            try:
                self.new_api.update_channel(patched)
            except Exception as exc:
                return {
                    "status": "write_failed",
                    "change_id": change_id,
                    "channel_id": change["channel_id"],
                    "error": str(exc),
                }
            try:
                readback = self.new_api.get_channel(int(change["channel_id"]))
            except Exception as exc:
                return {
                    "status": "verification_failed",
                    "change_id": change_id,
                    "channel_id": change["channel_id"],
                    "fields": ["readback"],
                    "error": str(exc),
                }
            failed = [
                field for field, value in before.items() if readback.get(field) != value
            ]
            failed.extend(_protected_field_changes(channel, readback, before))
            if failed:
                return {
                    "status": "verification_failed",
                    "change_id": change_id,
                    "fields": failed,
                }
            self.store.mark_rolled_back(change_id, _now())
            return {
                "status": "rolled_back",
                "change_id": change_id,
                "channel_id": change["channel_id"],
                "fields": sorted(before),
            }

    def _apply_or_report(
        self,
        *,
        run_id: str,
        created_at: str,
        preflight: dict[str, Any],
        channels: dict[int, dict[str, Any]],
        channel_snapshots: dict[int, dict[str, Any]],
        interrupted: bool,
        suggestions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if interrupted:
            return {"status": "interrupted", "changes": []}
        if self.config.mode == "dry_run":
            return {"status": "dry_run", "changes": []}
        if not preflight["application_allowed"]:
            return {
                "status": "blocked",
                "changes": [],
                "blocking_capabilities": preflight["blocking_capabilities"],
            }
        changes: list[dict[str, Any]] = []
        numeric_conflicts: set[int] = set()
        for suggestion in suggestions:
            channel_id = int(suggestion["channel_id"])
            current = self.new_api.get_channel(channel_id)
            snapshot = channel_snapshots.get(channel_id)
            if snapshot is None:
                changes.append(
                    {
                        "channel_id": channel_id,
                        "kind": "numeric",
                        "status": "blocked",
                        "reason": "preflight channel snapshot is unavailable",
                    }
                )
                continue
            external_changes = _snapshot_changes(snapshot, current)
            if external_changes:
                numeric_conflicts.add(channel_id)
                changes.append(
                    {
                        "channel_id": channel_id,
                        "kind": "numeric",
                        "status": "conflict",
                        "fields": external_changes,
                    }
                )
                continue
            changed_fields = {
                "priority": suggestion["proposed_priority"],
                "weight": suggestion["proposed_weight"],
            }
            changed_fields = {
                field: value
                for field, value in changed_fields.items()
                if current.get(field) != value
            }
            if not changed_fields:
                continue
            before = {field: current.get(field) for field in changed_fields}
            patched = {"id": channel_id, **changed_fields}
            try:
                self.new_api.update_channel(patched)
            except Exception as exc:
                changes.append(
                    {
                        "channel_id": channel_id,
                        "kind": "numeric",
                        "status": "write_failed",
                        "error": str(exc),
                    }
                )
                continue
            change_id = f"change-{uuid.uuid4().hex}"
            after = {field: changed_fields[field] for field in changed_fields}
            self.store.record_change(
                change_id=change_id,
                run_id=run_id,
                channel_id=channel_id,
                kind="numeric",
                before=before,
                after=after,
                created_at=created_at,
            )
            try:
                readback = self.new_api.get_channel(channel_id)
            except Exception as exc:
                changes.append(
                    {
                        "channel_id": channel_id,
                        "kind": "numeric",
                        "status": "verification_failed",
                        "change_id": change_id,
                        "fields": ["readback"],
                        "error": str(exc),
                    }
                )
                continue
            verification_failures = [
                field
                for field, value in changed_fields.items()
                if readback.get(field) != value
            ]
            verification_failures.extend(
                _protected_field_changes(snapshot, readback, changed_fields)
            )
            if verification_failures:
                changes.append(
                    {
                        "channel_id": channel_id,
                        "kind": "numeric",
                        "status": "verification_failed",
                        "change_id": change_id,
                        "fields": verification_failures,
                    }
                )
                continue
            changes.append(
                {
                    "change_id": change_id,
                    "channel_id": channel_id,
                    "kind": "numeric",
                    "status": "applied",
                    "before": before,
                    "after": after,
                }
            )
        for suggestion in suggestions:
            channel_id = int(suggestion["channel_id"])
            channel = channels[channel_id]
            if channel_id in numeric_conflicts:
                continue
            if suggestion["isolate"]:
                result = self._isolate_channel(
                    run_id=run_id,
                    created_at=created_at,
                    channel=channel,
                    preflight=preflight,
                    snapshot=channel_snapshots.get(channel_id),
                )
                if result is not None:
                    changes.append(result)
            if suggestion["restore"]:
                result = self._restore_channel(
                    run_id=run_id,
                    created_at=created_at,
                    channel_id=channel_id,
                )
                if result is not None:
                    changes.append(result)
        change_statuses = {item["status"] for item in changes}
        if "conflict" in change_statuses:
            status = "conflict"
        elif "blocked" in change_statuses:
            status = "blocked"
        elif change_statuses & {"write_failed", "verification_failed"}:
            status = "failed"
        elif change_statuses & {"applied", "restored"}:
            status = "applied"
        else:
            status = "no_changes"
        return {"status": status, "changes": changes}

    def _isolate_channel(
        self,
        *,
        run_id: str,
        created_at: str,
        channel: dict[str, Any],
        preflight: dict[str, Any],
        snapshot: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        channel_id = int(channel["id"])
        provider_name = channel.get("provider_name")
        original_request_model = channel.get("original_request_model")
        if not isinstance(provider_name, str) or not provider_name:
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "blocked",
                "reason": "provider_name is not configured",
            }
        alias_blockers = preflight.get("alias_action_blockers", [])
        if alias_blockers:
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "conflict" if "alias_name_conflicts" in alias_blockers else "blocked",
                "blocking_capabilities": alias_blockers,
            }
        if not isinstance(original_request_model, str):
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "blocked",
                "reason": "original request model is unavailable",
            }
        alias = f"{original_request_model}-{provider_name}"
        if snapshot is None:
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "blocked",
                "reason": "preflight channel snapshot is unavailable",
            }
        if "alias_name_conflicts" in alias_blockers:
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "conflict",
                "reason": "alias conflicts with an existing model or mapping",
            }
        final_upstream = channel.get("final_upstream_model")
        if (
            not isinstance(final_upstream, str)
            or final_upstream.startswith("[")
            or final_upstream == alias
        ):
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "blocked",
                "reason": "final upstream model is not safe for alias mapping",
            }
        current = self.new_api.get_channel(channel_id)
        current_models = split_models(current.get("models"))
        current_mapping = parse_json_object(
            current.get("model_mapping"), "model_mapping"
        )
        changed_since_preflight = _snapshot_changes(snapshot, current)
        if changed_since_preflight:
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "conflict",
                "fields": changed_since_preflight,
            }
        expected_models = list(channel.get("models", []))
        expected_mapping = dict(channel.get("model_mapping", {}))
        if (
            set(current_models) != set(expected_models)
            or current_mapping != expected_mapping
        ):
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "conflict",
                "fields": ["models", "model_mapping"],
            }
        if (
            alias in current_models
            or alias in current_mapping
            or alias in current_mapping.values()
        ):
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "conflict",
                "reason": "alias or mapping already exists",
            }
        next_models = [
            model for model in current_models if model != original_request_model
        ]
        next_models.append(alias)
        next_mapping = {**current_mapping, alias: final_upstream}
        if any(
            marker in mapping_chain(alias, next_mapping)
            for marker in ("[cycle]", "[invalid mapping]")
        ):
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "conflict",
                "reason": "alias mapping introduces a cycle",
            }
        before = {
            "models": current.get("models", ""),
            "model_mapping": current.get("model_mapping", "{}"),
        }
        after = {
            "models": ",".join(next_models),
            "model_mapping": json.dumps(next_mapping, ensure_ascii=False),
        }
        patched = {"id": channel_id, **after}
        try:
            self.new_api.update_channel(patched)
        except Exception as exc:
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "write_failed",
                "error": str(exc),
            }
        change_id = f"change-{uuid.uuid4().hex}"
        self.store.record_change(
            change_id=change_id,
            run_id=run_id,
            channel_id=channel_id,
            kind="alias_isolation",
            before=before,
            after=after,
            created_at=created_at,
        )
        try:
            readback = self.new_api.get_channel(channel_id)
        except Exception as exc:
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "verification_failed",
                "change_id": change_id,
                "fields": ["readback"],
                "error": str(exc),
            }
        expected_models_after = set(next_models)
        failures: list[str] = []
        if set(split_models(readback.get("models"))) != expected_models_after:
            failures.append("models")
        try:
            readback_mapping = parse_json_object(
                readback.get("model_mapping"), "model_mapping"
            )
        except ConfigError:
            failures.append("model_mapping")
        else:
            if readback_mapping != next_mapping:
                failures.append("model_mapping")
        try:
            if alias not in self.new_api.fixed_model_ids(channel_id):
                failures.append("fixed_channel_visibility")
        except Exception:
            failures.append("fixed_channel_visibility")
        failures.extend(
            _protected_field_changes(current, readback, after)
        )
        if failures:
            return {
                "channel_id": channel_id,
                "kind": "alias_isolation",
                "status": "verification_failed",
                "change_id": change_id,
                "fields": failures,
            }
        return {
            "change_id": change_id,
            "channel_id": channel_id,
            "kind": "alias_isolation",
            "status": "applied",
            "alias": alias,
            "final_upstream_model": final_upstream,
            "before": before,
            "after": after,
        }

    def _restore_channel(
        self,
        *,
        run_id: str,
        created_at: str,
        channel_id: int,
    ) -> dict[str, Any] | None:
        del run_id, created_at
        change = self.store.latest_change(
            channel_id=channel_id,
            kind="alias_isolation",
        )
        if change is None:
            return {
                "channel_id": channel_id,
                "kind": "alias_restore",
                "status": "blocked",
                "reason": "no unrolled alias change created by this tool",
            }
        current = self.new_api.get_channel(channel_id)
        conflicts = [
            field
            for field, value in change["after"].items()
            if current.get(field) != value
        ]
        if conflicts:
            return {
                "change_id": change["change_id"],
                "channel_id": channel_id,
                "kind": "alias_restore",
                "status": "conflict",
                "fields": conflicts,
            }
        patched = {"id": channel_id, **change["before"]}
        try:
            self.new_api.update_channel(patched)
        except Exception as exc:
            return {
                "change_id": change["change_id"],
                "channel_id": channel_id,
                "kind": "alias_restore",
                "status": "write_failed",
                "error": str(exc),
            }
        try:
            readback = self.new_api.get_channel(channel_id)
        except Exception as exc:
            return {
                "change_id": change["change_id"],
                "channel_id": channel_id,
                "kind": "alias_restore",
                "status": "verification_failed",
                "fields": ["readback"],
                "error": str(exc),
            }
        failures = [
            field
            for field, value in change["before"].items()
            if readback.get(field) != value
        ]
        failures.extend(_protected_field_changes(current, readback, change["before"]))
        if failures:
            return {
                "change_id": change["change_id"],
                "channel_id": channel_id,
                "kind": "alias_restore",
                "status": "verification_failed",
                "fields": failures,
            }
        self.store.mark_rolled_back(change["change_id"], _now())
        return {
            "change_id": change["change_id"],
            "channel_id": channel_id,
            "kind": "alias_restore",
            "status": "restored",
            "fields": sorted(change["before"]),
        }

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as handle:
            try:
                flock(handle.fileno(), LOCK_EX | LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("another lmdetect run is active") from exc
            try:
                yield
            finally:
                flock(handle.fileno(), LOCK_UN)


def _redact_report(value: Any, secrets: list[str]) -> Any:
    if isinstance(value, dict):
        return {
            key: _redact_report(item, secrets)
            for key, item in value.items()
            if key.lower() not in {"key", "apikey", "api_key", "token", "access_token"}
        }
    if isinstance(value, list):
        return [_redact_report(item, secrets) for item in value]
    if not isinstance(value, str):
        return value
    redacted = value
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


@contextmanager
def _termination_as_interrupt() -> Iterator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _interrupted_preflight(config: AppConfig) -> dict[str, Any]:
    channels: list[dict[str, Any]] = []
    for channel in config.channels:
        request_model = channel.request_model or config.target_model
        channels.append(
            {
                "id": channel.id,
                "priority": 0,
                "weight": 0,
                "models": [],
                "model_mapping": {},
                "target_model": config.target_model,
                "original_request_model": request_model,
                "request_model": request_model,
                "isolated": False,
                "mapping_chain": [request_model],
                "final_upstream_model": request_model,
                "provider_name": channel.provider_name,
                "api": channel.api,
                "checks": [],
            }
        )
    return {
        "schema": "lmdetect-preflight-v1",
        "version": "unknown",
        "target_model": config.target_model,
        "reference_model_id": config.reference_model_id,
        "capabilities": [],
        "blocking_capabilities": ["management_read", "reference_model"],
        "application_allowed": False,
        "alias_action_blockers": ["reference_model"],
        "channels": channels,
    }


def _new_run_id(*, prefix: str = "run") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _snapshot_changes(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> list[str]:
    return [
        field
        for field in sorted(set(expected) | set(actual))
        if (field in expected) != (field in actual)
        or actual.get(field) != expected.get(field)
    ]


def _protected_field_changes(
    expected: dict[str, Any],
    actual: dict[str, Any],
    changed_fields: dict[str, Any],
) -> list[str]:
    return [
        f"protected:{field}"
        for field in _snapshot_changes(
            {key: value for key, value in expected.items() if key not in changed_fields},
            {key: value for key, value in actual.items() if key not in changed_fields},
        )
    ]


def _channel_policy_view(channel: dict[str, Any]) -> dict[str, Any]:
    models = set(channel.get("models", []))
    request_model = str(channel.get("request_model"))
    original_request_model = str(
        channel.get("original_request_model", request_model)
    )
    provider_name = channel.get("provider_name")
    alias = (
        f"{original_request_model}-{provider_name}"
        if isinstance(provider_name, str) and provider_name
        else None
    )
    isolated = bool(
        channel.get("isolated")
        or (alias and alias in models and original_request_model not in models)
    )
    isolated_alias = channel.get("isolated_alias")
    if not isolated_alias and isolated:
        isolated_alias = alias
    others = sorted(
        model
        for model in models
        if model not in {request_model, original_request_model, isolated_alias}
    )
    return {
        **channel,
        "isolated": isolated,
        "isolated_alias": isolated_alias if isolated else None,
        "impacted_other_models": others,
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_log(path: Path, events: list[dict[str, Any]], secrets: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            sanitized = _redact_report(event, secrets)
            handle.write(json.dumps(sanitized, ensure_ascii=False) + "\n")
