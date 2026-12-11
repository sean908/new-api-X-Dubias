from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """The runtime configuration is invalid."""


_DOTENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _parse_dotenv_value(raw: str) -> str:
    value = raw.strip()
    if not value:
        return ""
    if value.startswith("'"):
        if len(value) < 2 or not value.endswith("'"):
            raise ConfigError("unterminated single-quoted dotenv value")
        return value[1:-1]
    if value.startswith('"'):
        if len(value) < 2 or not value.endswith('"'):
            raise ConfigError("unterminated double-quoted dotenv value")
        result: list[str] = []
        index = 1
        escapes = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
        while index < len(value) - 1:
            char = value[index]
            if char != "\\":
                result.append(char)
                index += 1
                continue
            index += 1
            if index >= len(value) - 1:
                raise ConfigError("unterminated escape in dotenv value")
            escaped = value[index]
            result.append(escapes.get(escaped, escaped))
            index += 1
        return "".join(result)
    return value.split(" #", 1)[0].rstrip()


def read_dotenv(path: Path) -> dict[str, str]:
    """Read dotenv data without executing shell syntax or expanding variables."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        if "=" not in stripped:
            raise ConfigError(f"invalid dotenv line {line_number}")
        key, raw = stripped.split("=", 1)
        key = key.strip()
        if not _DOTENV_KEY.fullmatch(key):
            raise ConfigError(f"invalid dotenv key on line {line_number}")
        values[key] = _parse_dotenv_value(raw)
    return values


@dataclass(frozen=True, slots=True)
class Credentials:
    base_url: str
    model_api_key: str
    admin_access_token: str


@dataclass(frozen=True, slots=True)
class ChannelConfig:
    id: int
    request_model: str | None
    provider_name: str | None
    api: str = "responses"


@dataclass(frozen=True, slots=True)
class AppConfig:
    path: Path
    project_root: Path
    raw: dict[str, Any]
    mode: str
    env_path: Path
    target_model: str
    reference_model_id: str | None
    channels: tuple[ChannelConfig, ...]
    base_url_env: str
    model_api_key_env: str
    admin_access_token_env: str
    high_priority: int
    observe_priority: int

    @classmethod
    def load(cls, path: Path) -> AppConfig:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"cannot read configuration: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError("configuration root must be an object")
        mode = raw.get("mode", "dry_run")
        if mode not in {"dry_run", "apply"}:
            raise ConfigError("mode must be dry_run or apply")
        target_model = raw.get("target_model")
        if not isinstance(target_model, str) or not target_model.strip():
            raise ConfigError("target_model must be a non-empty string")
        new_api = raw.get("new_api")
        if not isinstance(new_api, dict):
            raise ConfigError("new_api must be an object")
        env_refs = [
            new_api.get("base_url_env", "BASE_URL"),
            new_api.get("model_api_key_env", "NEW_API_MODEL_API_KEY"),
            new_api.get("admin_access_token_env", "NEW_API_ADMIN_TOKEN"),
        ]
        if not all(isinstance(value, str) and value for value in env_refs):
            raise ConfigError("new_api environment variable references must be strings")
        channel_values = raw.get("channels")
        if not isinstance(channel_values, list) or not channel_values:
            raise ConfigError("channels must be a non-empty array")
        channels: list[ChannelConfig] = []
        seen: set[int] = set()
        for item in channel_values:
            if not isinstance(item, dict):
                raise ConfigError("each channel must be an object")
            channel_id = item.get("id")
            if isinstance(channel_id, bool) or not isinstance(channel_id, int) or channel_id <= 0:
                raise ConfigError("channel id must be a positive integer")
            if channel_id in seen:
                raise ConfigError(f"duplicate channel id {channel_id}")
            seen.add(channel_id)
            request_model = item.get("request_model")
            provider_name = item.get("provider_name")
            api = item.get("api", "responses")
            if request_model is not None and (
                not isinstance(request_model, str) or not request_model.strip()
            ):
                raise ConfigError(f"channel {channel_id} request_model must be null or non-empty")
            if provider_name is not None and (
                not isinstance(provider_name, str) or not provider_name.strip()
            ):
                raise ConfigError(f"channel {channel_id} provider_name must be null or non-empty")
            if api not in {"responses", "chatcompletion", "message", "gemini"}:
                raise ConfigError(
                    f"channel {channel_id} api must be responses, "
                    "chatcompletion, message, or gemini"
                )
            channels.append(
                ChannelConfig(
                    id=channel_id,
                    request_model=request_model,
                    provider_name=provider_name,
                    api=str(api),
                )
            )
        env_name = raw.get("env_file", ".env")
        if not isinstance(env_name, str) or not env_name:
            raise ConfigError("env_file must be a non-empty string")
        configured_root = raw.get("project_root")
        if configured_root is not None:
            if not isinstance(configured_root, str) or not configured_root:
                raise ConfigError("project_root must be a non-empty path")
            root = (path.resolve().parent / configured_root).resolve()
        else:
            root = _infer_project_root(path.resolve())
        env_path = (root / env_name).resolve()
        reference = raw.get("reference_model_id")
        if reference is not None and not isinstance(reference, str):
            raise ConfigError("reference_model_id must be null or a string")
        confirmed = raw.get("confirmed_capabilities", [])
        allowed_confirmed = {
            "management_write",
            "management_scope",
            "channel_field_updates",
            "fixed_channel_permission",
            "model_call_permission",
            "alias_routing",
            "alias_visibility",
            "alias_billing",
        }
        if not isinstance(confirmed, list) or any(
            not isinstance(value, str) or value not in allowed_confirmed
            for value in confirmed
        ):
            raise ConfigError(
                "confirmed_capabilities must contain only known capability names"
            )
        low = raw.get("low_confidence", 88)
        high = raw.get("high_confidence", 95)
        if (
            isinstance(low, bool)
            or not isinstance(low, (int, float))
            or isinstance(high, bool)
            or not isinstance(high, (int, float))
            or not 0 <= float(low) < float(high) <= 100
        ):
            raise ConfigError(
                "confidence thresholds must satisfy 0 <= low < high <= 100"
            )
        priority = raw.get("priority", {})
        if not isinstance(priority, dict):
            raise ConfigError("priority must be an object")
        high_priority = priority.get("high", 100)
        observe_priority = priority.get("observe", 50)
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (high_priority, observe_priority)
        ):
            raise ConfigError("priority.high and priority.observe must be non-negative integers")
        return cls(
            path=path.resolve(),
            project_root=root,
            raw=raw,
            mode=mode,
            env_path=env_path,
            target_model=target_model,
            reference_model_id=reference,
            channels=tuple(channels),
            base_url_env=env_refs[0],
            model_api_key_env=env_refs[1],
            admin_access_token_env=env_refs[2],
            high_priority=high_priority,
            observe_priority=observe_priority,
        )

    def credentials(self, override_env_path: Path | None = None) -> Credentials:
        values = read_dotenv(override_env_path or self.env_path)
        required = (self.base_url_env, self.model_api_key_env, self.admin_access_token_env)
        missing = [name for name in required if not values.get(name)]
        if missing:
            raise ConfigError(f"missing required environment values: {', '.join(missing)}")
        return Credentials(
            base_url=values[self.base_url_env],
            model_api_key=values[self.model_api_key_env],
            admin_access_token=values[self.admin_access_token_env],
        )

    def with_mode(self, mode: str | None) -> AppConfig:
        if mode is None:
            return self
        if mode not in {"dry_run", "apply"}:
            raise ConfigError("mode must be dry_run or apply")
        return replace(self, mode=mode, raw={**self.raw, "mode": mode})


def parse_json_object(value: object, field: str) -> dict[str, Any]:
    if value in (None, ""):
        return {}
    if isinstance(value, dict):
        return dict(value)
    if not isinstance(value, str):
        raise ConfigError(f"{field} must contain a JSON object string")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{field} contains invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigError(f"{field} must contain a JSON object")
    return parsed


def _infer_project_root(config_path: Path) -> Path:
    for candidate in (config_path.parent, *config_path.parents):
        if (candidate / ".git").exists():
            return candidate
    if config_path.parent.name == "config":
        return config_path.parent.parent
    return config_path.parent


def split_models(value: object) -> list[str]:
    if not isinstance(value, str):
        return []
    return [part.strip() for part in value.strip(",").split(",") if part.strip()]


def mapping_chain(model: str, mapping: dict[str, Any]) -> list[str]:
    chain = [model]
    seen = {model}
    current = model
    while current in mapping:
        target = mapping[current]
        if not isinstance(target, str) or not target:
            chain.append("[invalid mapping]")
            break
        chain.append(target)
        if target in seen:
            chain.append("[cycle]")
            break
        seen.add(target)
        current = target
    return chain
