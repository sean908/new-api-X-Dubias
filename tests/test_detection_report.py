from __future__ import annotations

import unittest

from lmdetect.detection import normalize_report


def report(*, probability_status: str = "reference_calibrated") -> dict[str, object]:
    results = [
        {
            "model": "gpt-6.1-sol-ref",
            "display_name": "GPT 6.1 Sol",
            "probability": 0.97,
            "score": 1.23,
        },
        {
            "model": "gpt-6-astra",
            "display_name": "GPT 6 Astra",
            "probability": 0.03,
            "score": 0.98,
        },
    ]
    analysis = {
        "results": results,
        "probability_status": probability_status,
        "used_outputs": 3,
        "decision": "ranked",
    }
    samples = [
        {
            "state": "complete",
            "startedAt": 1000,
            "finishedAt": 4000,
            "firstByteMs": 650,
            "text": "1,2,3",
        },
        {
            "state": "complete",
            "startedAt": 5000,
            "finishedAt": 8000,
            "firstByteMs": 700,
            "text": "4,5,6",
        },
        {
            "state": "complete",
            "startedAt": 9000,
            "finishedAt": 12000,
            "firstByteMs": 750,
            "text": "7,8,9",
        },
    ]
    return {
        "schema": "fpd-detection-v1",
        "request": {"model": "gpt-6.1-sol"},
        "bank": {"reference_sha256": "bank-sha"},
        "rounds": [
            {
                "samples": samples,
                "analysis": analysis,
            }
        ],
        "analysis": analysis,
        "completed_rounds": 1,
        "scored_rounds": 1,
    }


class DetectionReportTests(unittest.TestCase):
    def test_calibrated_target_probability_and_distinct_timings_are_preserved(self) -> None:
        timings = [
            {
                "request_index": 1,
                "first_text_ms": 1480,
                "first_text_to_complete_ms": 1520,
            },
            {
                "request_index": 2,
                "first_text_ms": 1510,
                "first_text_to_complete_ms": 1490,
            },
            {
                "request_index": 3,
                "first_text_ms": 1540,
                "first_text_to_complete_ms": 1460,
            },
        ]
        result = normalize_report(
            report(),
            channel_id=9,
            request_model="gpt-6.1-sol",
            target_model="gpt-6.1-sol-target",
            api="responses",
            reference_model_id="gpt-6.1-sol-ref",
            detector_version="lmfpd@0.0.1",
            timing_records=timings,
        )

        self.assertEqual(result["status"], "scored")
        self.assertAlmostEqual(result["target_probability"], 97.0)
        self.assertEqual(result["first_candidate"], "gpt-6.1-sol-ref")
        self.assertAlmostEqual(result["first_candidate_probability"], 97.0)
        self.assertEqual(result["valid_samples"], 3)
        self.assertEqual(result["detector_version"], "lmfpd@0.0.1")
        self.assertEqual(result["reference_bank_id"], "bank-sha")
        self.assertEqual(result["first_byte_ms"], 700)
        self.assertEqual(result["first_text_ms"], 1510)
        self.assertEqual(result["first_text_to_complete_ms"], 1490)
        self.assertEqual(result["total_ms"], 3000)
        self.assertEqual(result["samples"][0]["channel_id"], 9)
        self.assertEqual(result["samples"][0]["target_model"], "gpt-6.1-sol-target")
        self.assertEqual(result["samples"][0]["request_model"], "gpt-6.1-sol")
        self.assertEqual(result["samples"][0]["api"], "responses")
        self.assertEqual(result["samples"][0]["state"], "complete")
        self.assertIsNone(result["samples"][0]["error"])

    def test_unconfirmed_reference_id_never_exposes_target_confidence(self) -> None:
        result = normalize_report(
            report(),
            channel_id=9,
            request_model="gpt-6.1-sol",
            reference_model_id=None,
            detector_version="lmfpd@0.0.1",
        )

        self.assertEqual(result["status"], "reference_unconfirmed")
        self.assertIsNone(result["target_probability"])
        self.assertEqual(result["first_candidate"], "gpt-6.1-sol-ref")
        self.assertEqual(result["valid_samples"], 3)

    def test_missing_target_candidate_is_not_interpreted_as_low_confidence(self) -> None:
        value = report()
        analysis = value["analysis"]
        assert isinstance(analysis, dict)
        analysis["results"] = [
            {
                "model": "another-model",
                "probability": 1.0,
                "score": 1.0,
            }
        ]

        result = normalize_report(
            value,
            channel_id=9,
            request_model="gpt-6.1-sol",
            reference_model_id="gpt-6.1-sol-ref",
            detector_version="lmfpd@0.0.1",
        )

        self.assertEqual(result["status"], "target_missing")
        self.assertIsNone(result["target_probability"])
        self.assertEqual(result["first_candidate"], "another-model")

    def test_uncalibrated_and_failed_results_are_distinct(self) -> None:
        uncalibrated = normalize_report(
            report(probability_status="unavailable"),
            channel_id=9,
            request_model="gpt-6.1-sol",
            reference_model_id="gpt-6.1-sol-ref",
            detector_version="lmfpd@0.0.1",
        )
        self.assertEqual(uncalibrated["status"], "uncalibrated")
        self.assertIsNone(uncalibrated["target_probability"])

        failed_report = report()
        rounds = failed_report["rounds"]
        assert isinstance(rounds, list)
        round_value = rounds[0]
        assert isinstance(round_value, dict)
        samples = round_value["samples"]
        assert isinstance(samples, list)
        for sample in samples:
            assert isinstance(sample, dict)
            sample["state"] = "failed"
            sample["error"] = "Timed out waiting for the first SSE byte."
        round_value["analysis"] = {}

        failed = normalize_report(
            failed_report,
            channel_id=9,
            request_model="gpt-6.1-sol",
            reference_model_id="gpt-6.1-sol-ref",
            detector_version="lmfpd@0.0.1",
        )
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["valid_samples"], 0)
        self.assertIn("Timed out", failed["error"])

    def test_used_outputs_does_not_replace_missing_successful_samples(self) -> None:
        value = report()
        rounds = value["rounds"]
        assert isinstance(rounds, list)
        round_value = rounds[0]
        assert isinstance(round_value, dict)
        round_value["samples"] = []

        result = normalize_report(
            value,
            channel_id=9,
            request_model="gpt-6.1-sol",
            reference_model_id="gpt-6.1-sol-ref",
            detector_version="lmfpd@0.0.1",
        )

        self.assertEqual(result["valid_samples"], 0)
        self.assertEqual(result["status"], "unscored")
        self.assertIsNone(result["target_probability"])


if __name__ == "__main__":
    unittest.main()
