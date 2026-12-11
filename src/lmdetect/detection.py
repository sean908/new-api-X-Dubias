from __future__ import annotations

from statistics import median
from typing import Any


ACCEPTED_SAMPLE_STATES = {"complete"}


def _percentage(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if 0 <= number <= 1:
        number *= 100
    return round(number, 4)


def _analysis(report: dict[str, Any]) -> dict[str, Any]:
    value = report.get("analysis")
    if isinstance(value, dict):
        return value
    rounds = report.get("rounds")
    if isinstance(rounds, list):
        for round_value in reversed(rounds):
            if isinstance(round_value, dict) and isinstance(round_value.get("analysis"), dict):
                return round_value["analysis"]
    return {}


def _samples(report: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    result: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    rounds = report.get("rounds")
    if not isinstance(rounds, list):
        return result
    for round_value in rounds:
        if not isinstance(round_value, dict):
            continue
        values = round_value.get("samples")
        if not isinstance(values, list):
            continue
        for sample in values:
            if isinstance(sample, dict):
                result.append((sample, round_value))
    return result


def normalize_report(
    report: dict[str, Any],
    *,
    channel_id: int,
    request_model: str,
    target_model: str | None = None,
    api: str | None = None,
    reference_model_id: str | None,
    detector_version: str,
    timing_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    analysis = _analysis(report)
    results = analysis.get("results")
    ranked = (
        [item for item in results if isinstance(item, dict)]
        if isinstance(results, list)
        else []
    )
    first = ranked[0] if ranked else {}
    first_candidate = first.get("model")
    if not isinstance(first_candidate, str):
        first_candidate = first.get("display_name")
    if not isinstance(first_candidate, str):
        first_candidate = None
    first_probability = _percentage(first.get("probability"))

    target_probability: float | None = None
    if reference_model_id:
        for candidate in ranked:
            if candidate.get("model") == reference_model_id:
                target_probability = _percentage(candidate.get("probability"))
                break

    sample_pairs = _samples(report)
    valid_samples = sum(
        1
        for sample, _ in sample_pairs
        if sample.get("state") in ACCEPTED_SAMPLE_STATES
    )
    errors = [
        str(sample["error"])
        for sample, _ in sample_pairs
        if isinstance(sample.get("error"), str) and sample["error"]
    ]
    probability_status = analysis.get("probability_status")
    if valid_samples == 0:
        status = "failed" if errors else "unscored"
    elif valid_samples < 3:
        status = "unscored"
    elif reference_model_id is None:
        status = "reference_unconfirmed"
        target_probability = None
    elif probability_status != "reference_calibrated":
        status = "uncalibrated"
        target_probability = None
    elif not ranked:
        status = "unscored"
        target_probability = None
    elif not any(candidate.get("model") == reference_model_id for candidate in ranked):
        status = "target_missing"
        target_probability = None
    else:
        status = "scored"
    if status != "scored":
        target_probability = None
    elif target_probability is None:
        status = "unscored"

    timing_by_index = {
        int(item["request_index"]): item
        for item in (timing_records or [])
        if isinstance(item.get("request_index"), int)
    }
    sample_rows: list[dict[str, Any]] = []
    for index, (sample, _) in enumerate(sample_pairs, 1):
        started = sample.get("startedAt")
        finished = sample.get("finishedAt")
        total = (
            finished - started
            if isinstance(started, (int, float))
            and isinstance(finished, (int, float))
            and not isinstance(started, bool)
            and not isinstance(finished, bool)
            else None
        )
        timing = timing_by_index.get(index, {})
        first_text = timing.get("first_text_ms")
        tail = timing.get("first_text_to_complete_ms")
        sample_rows.append(
            {
                "index": index,
                "channel_id": channel_id,
                "target_model": target_model or request_model,
                "request_model": request_model,
                "api": api,
                "state": sample.get("state"),
                "first_byte_ms": sample.get("firstByteMs"),
                "first_text_ms": first_text,
                "first_text_to_complete_ms": tail,
                "total_ms": total,
                "response_model": sample.get("responseModel"),
                "error": sample.get("error"),
            }
        )

    def sample_median(key: str) -> float | None:
        values = [
            float(row[key])
            for row in sample_rows
            if isinstance(row.get(key), (int, float))
            and not isinstance(row.get(key), bool)
        ]
        return float(median(values)) if values else None

    bank = report.get("bank")
    bank_id = bank.get("reference_sha256") if isinstance(bank, dict) else None
    return {
        "channel_id": channel_id,
        "target_model": target_model
        or (
            report.get("request", {}).get("model")
            if isinstance(report.get("request"), dict)
            else None
        ),
        "request_model": request_model,
        "api": api,
        "reference_model_id": reference_model_id,
        "status": status,
        "target_probability": target_probability,
        "first_candidate": first_candidate,
        "first_candidate_probability": first_probability,
        "valid_samples": valid_samples,
        "detector_version": detector_version,
        "reference_bank_id": bank_id,
        "first_byte_ms": sample_median("first_byte_ms"),
        "first_text_ms": sample_median("first_text_ms"),
        "first_text_to_complete_ms": sample_median(
            "first_text_to_complete_ms"
        ),
        "total_ms": sample_median("total_ms"),
        "error": "; ".join(errors) if errors else None,
        "samples": sample_rows,
    }
