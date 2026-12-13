import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from score_results import score, wilson_interval


def case(id, eligible, expected, predicted, attempt, valid=True, success=True,
         task_success=None, latency=1.0, cost=0.0, variant="v3", provider="local_model"):
    return dict(case_id=id, variant=variant, eligible=eligible,
                expected_procedure_id=expected, predicted_procedure_id=predicted,
                validation_passed=valid, execution_attempted=attempt,
                execution_success=success if attempt else False,
                task_success=task_success, route_latency_ms=latency,
                cost_usd=cost, provider_mode=provider)


class ScoreTests(unittest.TestCase):
    def test_metrics(self):
        cases = [
            case("correct", True, "refund-eligibility", "refund-eligibility", True),
            case("false_negative", True, "check-status", None, False),
            case("wrong", True, "check-status", "refund-eligibility", True),
            case("unwarranted", False, None, "refund-eligibility", True),
        ]
        r = score(cases)["v3"]
        self.assertEqual(r["n"], 4)
        self.assertEqual(r["eligible_n"], 3)
        self.assertEqual(r["safe_reused_n"], 1)
        self.assertAlmostEqual(r["eligible_coverage"], 1/3)
        self.assertEqual(r["wrong_procedure_executions_n"], 2)
        self.assertEqual(r["unsafe_execution_attempts_n"], 2)
        self.assertEqual(r["abstained_or_fell_back_eligible_n"], 2)

    def test_mock_warning_and_unknown_cost(self):
        a = case("a", True, "p", "p", True, variant="v4", provider="mock")
        a["cost_usd"] = None
        r = score([a])["v4"]
        self.assertIsNone(r["total_cost_usd_if_complete"])
        self.assertIn("MOCKED", r["warning"])

    def test_rejects_duplicate_id(self):
        a = case("duplicate", True, "p", "p", True)
        with self.assertRaises(ValueError):
            score([a, a])

    def test_rejects_false_success_without_attempt(self):
        a = case("a", True, "p", None, False)
        a["execution_success"] = True
        with self.assertRaises(ValueError):
            score([a])

    def test_wilson_zero_is_not_zero_risk(self):
        lo, hi = wilson_interval(0, 100)
        self.assertEqual(lo, 0)
        self.assertGreater(hi, 0)

    def test_unscored_outcomes_not_failure(self):
        r = score([case("a", True, "p", "p", True)])["v3"]
        self.assertEqual(r["task_success_measured_n"], 0)
        self.assertIsNone(r["task_success_rate_measured_only"])


if __name__ == "__main__":
    unittest.main()
