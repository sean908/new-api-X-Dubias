from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any, Iterable


HIGH_PRIORITY = 100
OBSERVE_PRIORITY = 50


def classify(score: object, low: float = 88.0, high: float = 95.0) -> str:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return "unscored"
    if score >= high:
        return "high"
    if score < low:
        return "low"
    return "observe"


def _classified_result(
    row: dict[str, Any],
    *,
    low: float,
    high: float,
) -> str:
    if row.get("status") != "scored":
        return "unscored"
    valid_samples = row.get("valid_samples")
    if (
        isinstance(valid_samples, bool)
        or not isinstance(valid_samples, int)
        or valid_samples < 3
    ):
        return "unscored"
    return classify(row.get("target_probability"), low=low, high=high)


def _streak(
    current_classification: str,
    current_rows: list[dict[str, Any]],
    history_rows: Iterable[dict[str, Any]],
    *,
    low: float,
    high: float,
) -> int:
    if current_classification not in {"high", "low"}:
        return 0
    count = 1
    for row in history_rows:
        classification = _classified_result(row, low=low, high=high)
        if classification != current_classification:
            break
        count += 1
    return count


def _metric_percentiles(observations: list[dict[str, Any]], key: str) -> dict[int, float]:
    values: list[tuple[float, int]] = []
    for item in observations:
        value = item.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        values.append((float(value), int(item["channel_id"])))
    if len(values) < 2:
        return {}
    ordered = sorted(values, key=lambda item: item[0])
    groups: list[list[tuple[float, int]]] = []
    for item in ordered:
        if not groups or item[0] != groups[-1][0][0]:
            groups.append([item])
        else:
            groups[-1].append(item)
    if len(groups) == 1:
        return {}
    denominator = len(values) - 1
    result: dict[int, float] = {}
    start = 0
    for group in groups:
        end = start + len(group) - 1
        average_rank = (start + end) / 2
        percentile = (denominator - average_rank) / denominator * 100
        for _, channel_id in group:
            result[channel_id] = percentile
        start = end + 1
    return result


def _composite_weights(observations: list[dict[str, Any]]) -> dict[int, int]:
    first = _metric_percentiles(observations, "first_text_ms")
    tail = _metric_percentiles(observations, "first_text_to_complete_ms")
    if not first and not tail:
        return {}
    if not first:
        first_values = _valid_metric_values(observations, "first_text_ms")
        if len(first_values) > 1 and len({value for value, _ in first_values}) == 1:
            first = {channel_id: 50 for _, channel_id in first_values}
    if not tail:
        tail_values = _valid_metric_values(observations, "first_text_to_complete_ms")
        if len(tail_values) > 1 and len({value for value, _ in tail_values}) == 1:
            tail = {channel_id: 50 for _, channel_id in tail_values}
    comparable = set(first) | set(tail)
    result: dict[int, int] = {}
    for channel_id in comparable:
        scores = [
            metric[channel_id]
            for metric in (first, tail)
            if channel_id in metric
        ]
        result[channel_id] = round(sum(scores) / len(scores))
    return result


def _valid_metric_values(
    observations: list[dict[str, Any]], key: str
) -> list[tuple[float, int]]:
    return [
        (float(item[key]), int(item["channel_id"]))
        for item in observations
        if isinstance(item.get(key), (int, float))
        and not isinstance(item.get(key), bool)
    ]


def evaluate_policy(
    observations: list[dict[str, Any]],
    *,
    history: dict[int, list[dict[str, Any]]],
    channels: dict[int, dict[str, Any]],
    low: float = 88.0,
    high: float = 95.0,
    high_priority: int = HIGH_PRIORITY,
    observe_priority: int = OBSERVE_PRIORITY,
) -> dict[str, Any]:
    enriched: list[dict[str, Any]] = []
    for item in observations:
        row = dict(item)
        row["classification"] = _classified_result(
            row,
            low=low,
            high=high,
        )
        row["streak"] = _streak(
            row["classification"],
            enriched,
            history.get(int(row["channel_id"]), []),
            low=low,
            high=high,
        )
        enriched.append(row)

    tiers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in enriched:
        if item["classification"] in {"high", "observe"}:
            tiers[item["classification"]].append(item)
    suggested_weights: dict[int, int] = {}
    for tier_items in tiers.values():
        suggested_weights.update(_composite_weights(tier_items))

    suggestions: list[dict[str, Any]] = []
    for item in enriched:
        channel_id = int(item["channel_id"])
        classification = item["classification"]
        channel = channels.get(channel_id, {"id": channel_id})
        current_priority = int(channel.get("priority", 0))
        current_weight = int(channel.get("weight", 0))
        proposed_priority = current_priority
        proposed_weight = current_weight
        if classification == "high":
            proposed_priority = high_priority
            proposed_weight = suggested_weights.get(channel_id, current_weight)
        elif classification == "observe":
            proposed_priority = observe_priority
            proposed_weight = suggested_weights.get(channel_id, current_weight)

        streak = int(item["streak"])
        isolate = classification == "low" and streak >= 3 and not channel.get(
            "isolated", False
        )
        restore = (
            classification == "high"
            and streak >= 3
            and bool(channel.get("isolated", False))
        )
        reasons = [
            f"target confidence classified as {classification}",
            f"contiguous {classification} streak is {streak}",
        ]
        if classification == "low":
            reasons.append("low-confidence channels keep current priority and weight")
        if isolate:
            reasons.append("three contiguous low-confidence results request isolation")
        if restore:
            reasons.append("three contiguous high-confidence results request restoration")
        suggestions.append(
            {
                "channel_id": channel_id,
                "classification": classification,
                "target_probability": item.get("target_probability"),
                "streak": streak,
                "current_priority": current_priority,
                "proposed_priority": proposed_priority,
                "current_weight": current_weight,
                "proposed_weight": proposed_weight,
                "isolate": isolate,
                "restore": restore,
                "reasons": reasons,
                "impacted_other_models": channel.get("impacted_other_models", []),
            }
        )
    return {
        "thresholds": {"low": low, "high": high},
        "observations": enriched,
        "suggestions": suggestions,
    }


def median_duration(samples: list[dict[str, Any]], key: str) -> float | None:
    values = [
        float(sample[key])
        for sample in samples
        if isinstance(sample.get(key), (int, float))
        and not isinstance(sample.get(key), bool)
    ]
    return median(values) if values else None
