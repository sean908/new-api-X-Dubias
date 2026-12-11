from __future__ import annotations

import unittest

from lmdetect.policy import evaluate_policy


def observation(
    channel_id: int,
    score: float | None,
    *,
    first_text_ms: float | None = 100,
    tail_ms: float | None = 100,
    status: str = "scored",
) -> dict[str, object]:
    return {
        "channel_id": channel_id,
        "target_probability": score,
        "status": status,
        "first_text_ms": first_text_ms,
        "first_text_to_complete_ms": tail_ms,
        "valid_samples": 3 if score is not None else 0,
    }


class PolicyBoundaryTests(unittest.TestCase):
    def test_categories_use_inclusive_high_and_low_boundaries(self) -> None:
        channels = {
            1: {"id": 1, "priority": 5, "weight": 40, "isolated": False},
            2: {"id": 2, "priority": 5, "weight": 40, "isolated": False},
            3: {"id": 3, "priority": 5, "weight": 40, "isolated": False},
            4: {"id": 4, "priority": 5, "weight": 40, "isolated": False},
            5: {"id": 5, "priority": 5, "weight": 40, "isolated": False},
        }
        result = evaluate_policy(
            [
                observation(1, 95),
                observation(2, 94.999),
                observation(3, 88),
                observation(4, 87.999),
                observation(5, None, status="unscored"),
            ],
            history={},
            channels=channels,
        )
        classes = {
            item["channel_id"]: item["classification"] for item in result["observations"]
        }
        self.assertEqual(classes[1], "high")
        self.assertEqual(classes[2], "observe")
        self.assertEqual(classes[3], "observe")
        self.assertEqual(classes[4], "low")
        self.assertEqual(classes[5], "unscored")

    def test_three_contiguous_low_results_suggest_isolation_but_low_does_not_change_numbers(
        self,
    ) -> None:
        channels = {9: {"id": 9, "priority": 7, "weight": 33, "isolated": False}}
        history = {
            9: [
                observation(9, 80),
                observation(9, 82),
            ]
        }

        result = evaluate_policy(
            [observation(9, 79, first_text_ms=None, tail_ms=None)],
            history=history,
            channels=channels,
        )

        suggestion = result["suggestions"][0]
        self.assertEqual(suggestion["streak"], 3)
        self.assertTrue(suggestion["isolate"])
        self.assertEqual(suggestion["current_priority"], 7)
        self.assertEqual(suggestion["proposed_priority"], 7)
        self.assertEqual(suggestion["current_weight"], 33)
        self.assertEqual(suggestion["proposed_weight"], 33)

    def test_observe_or_failure_breaks_a_low_streak(self) -> None:
        channels = {9: {"id": 9, "priority": 7, "weight": 33, "isolated": False}}
        history = {
            9: [
                observation(9, 90),
                observation(9, 80),
                observation(9, 81),
            ]
        }

        result = evaluate_policy(
            [observation(9, 79)],
            history=history,
            channels=channels,
        )
        self.assertEqual(result["suggestions"][0]["streak"], 1)
        self.assertFalse(result["suggestions"][0]["isolate"])

        result = evaluate_policy(
            [observation(9, None, status="failed")],
            history={9: [observation(9, 70), observation(9, 71)]},
            channels=channels,
        )
        self.assertEqual(result["suggestions"][0]["classification"], "unscored")
        self.assertEqual(result["suggestions"][0]["streak"], 0)

    def test_non_scored_results_never_participate_in_policy(self) -> None:
        channels = {
            1: {"id": 1, "priority": 5, "weight": 20, "isolated": False},
            2: {"id": 2, "priority": 5, "weight": 20, "isolated": False},
            3: {"id": 3, "priority": 5, "weight": 20, "isolated": False},
        }
        result = evaluate_policy(
            [
                observation(1, 70, status="failed"),
                observation(2, 97, status="uncalibrated"),
                {
                    **observation(3, 70, status="scored"),
                    "valid_samples": 2,
                },
            ],
            history={
                1: [observation(1, 70), observation(1, 71)],
                2: [observation(2, 97), observation(2, 98)],
                3: [observation(3, 70), observation(3, 71)],
            },
            channels=channels,
        )

        self.assertEqual(
            [item["classification"] for item in result["observations"]],
            ["unscored", "unscored", "unscored"],
        )
        self.assertTrue(
            all(item["streak"] == 0 for item in result["observations"])
        )
        self.assertTrue(
            all(
                item["current_priority"] == item["proposed_priority"]
                and item["current_weight"] == item["proposed_weight"]
                for item in result["suggestions"]
            )
        )

    def test_three_high_results_restore_an_existing_isolation(self) -> None:
        channels = {9: {"id": 9, "priority": 7, "weight": 33, "isolated": True}}
        history = {9: [observation(9, 96), observation(9, 97)]}

        result = evaluate_policy(
            [observation(9, 98)],
            history=history,
            channels=channels,
        )

        suggestion = result["suggestions"][0]
        self.assertTrue(suggestion["restore"])
        self.assertEqual(suggestion["streak"], 3)
        self.assertEqual(suggestion["proposed_priority"], 100)


class PolicyWeightTests(unittest.TestCase):
    def test_same_tier_ranks_both_durations_and_preserves_ties(self) -> None:
        channels = {
            1: {"id": 1, "priority": 1, "weight": 10, "isolated": False},
            2: {"id": 2, "priority": 2, "weight": 20, "isolated": False},
            3: {"id": 3, "priority": 3, "weight": 30, "isolated": False},
            4: {"id": 4, "priority": 4, "weight": 40, "isolated": False},
        }
        result = evaluate_policy(
            [
                observation(1, 96, first_text_ms=100, tail_ms=100),
                observation(2, 97, first_text_ms=200, tail_ms=200),
                observation(3, 98, first_text_ms=300, tail_ms=300),
                observation(4, 99, first_text_ms=500, tail_ms=500),
            ],
            history={},
            channels=channels,
        )
        suggestions = {item["channel_id"]: item for item in result["suggestions"]}
        self.assertEqual(suggestions[1]["proposed_weight"], 100)
        self.assertEqual(suggestions[2]["proposed_weight"], 67)
        self.assertEqual(suggestions[3]["proposed_weight"], 33)
        self.assertEqual(suggestions[4]["proposed_weight"], 0)
        self.assertTrue(all(item["proposed_priority"] == 100 for item in suggestions.values()))

    def test_single_comparable_channel_or_all_tied_preserves_weight(self) -> None:
        single = evaluate_policy(
            [observation(1, 96)],
            history={},
            channels={1: {"id": 1, "priority": 4, "weight": 77, "isolated": False}},
        )
        self.assertEqual(single["suggestions"][0]["proposed_weight"], 77)

        tied = evaluate_policy(
            [
                observation(1, 96, first_text_ms=100, tail_ms=100),
                observation(2, 96, first_text_ms=100, tail_ms=100),
            ],
            history={},
            channels={
                1: {"id": 1, "priority": 4, "weight": 11, "isolated": False},
                2: {"id": 2, "priority": 4, "weight": 22, "isolated": False},
            },
        )
        weights = {
            item["channel_id"]: item["proposed_weight"] for item in tied["suggestions"]
        }
        self.assertEqual(weights, {1: 11, 2: 22})

    def test_one_tied_metric_does_not_discard_the_other_metric_ranking(self) -> None:
        result = evaluate_policy(
            [
                observation(1, 96, first_text_ms=100, tail_ms=100),
                observation(2, 96, first_text_ms=100, tail_ms=200),
                observation(3, 96, first_text_ms=100, tail_ms=300),
            ],
            history={},
            channels={
                1: {"id": 1, "priority": 4, "weight": 10},
                2: {"id": 2, "priority": 4, "weight": 20},
                3: {"id": 3, "priority": 4, "weight": 30},
            },
        )

        weights = {
            item["channel_id"]: item["proposed_weight"]
            for item in result["suggestions"]
        }
        self.assertEqual(weights, {1: 75, 2: 50, 3: 25})

    def test_priority_defaults_can_be_overridden_without_changing_thresholds(self) -> None:
        result = evaluate_policy(
            [observation(1, 96), observation(2, 90)],
            history={},
            channels={
                1: {"id": 1, "priority": 4, "weight": 10},
                2: {"id": 2, "priority": 5, "weight": 20},
            },
            high_priority=87,
            observe_priority=43,
        )

        priorities = {
            item["channel_id"]: item["proposed_priority"]
            for item in result["suggestions"]
        }
        self.assertEqual(priorities, {1: 87, 2: 43})
        self.assertEqual(result["thresholds"], {"low": 88.0, "high": 95.0})


if __name__ == "__main__":
    unittest.main()
