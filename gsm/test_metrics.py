
import unittest
from decimal import Decimal

from metrics import (
    extract_number,
    extract_agent_answer,
    extract_ground_truth,
    is_correct,
    majority_answer,
    summarize_log,
)


class TestMetrics(unittest.TestCase):

    # Original tests

    def test_extract_boxed_answer(self):
        self.assertEqual(
            extract_number("The answer is \\boxed{42}."),
            Decimal("42"),
        )

    def test_extract_gsm8k_ground_truth(self):
        self.assertEqual(
            extract_number("Reasoning here. #### 16"),
            Decimal("16"),
        )

    def test_correct_numerical_answer(self):
        self.assertTrue(is_correct("\\boxed{42}", "#### 42"))

    def test_incorrect_numerical_answer(self):
        self.assertFalse(is_correct("\\boxed{42}", "#### 43"))

    def test_strict_majority(self):
        answers = ["16", "16", "14"]
        self.assertEqual(
            majority_answer(answers),
            Decimal("16"),
        )

    def test_no_majority(self):
        answers = ["16", "14", "12"]
        self.assertIsNone(majority_answer(answers))

    def test_unparseable_answer_does_not_create_majority(self):
        answers = ["16", "unparseable", "14"]
        self.assertIsNone(majority_answer(answers))

    def test_existing_generator_format(self):
        data = {
            "Question 1": {
                "ground_truth": "#### 16",
                "answers_by_round": [
                    {
                        "agent_1": "14",
                        "agent_2": "16",
                        "agent_3": "16",
                    }
                ],
            }
        }

        result = summarize_log(data)

        self.assertEqual(
            result["majority_answer_accuracy"],
            1.0,
        )

    # New tests for Thet's LOG_SCHEMA.md

    def test_ground_truth_uses_first_gsm8k_marker(self):
        text = "First calculation #### 42. Later note #### 99."

        self.assertEqual(
            extract_ground_truth(text),
            Decimal("42"),
        )

    def test_agent_uses_last_boxed_answer(self):
        text = (
            "Initial answer \\boxed{12}. "
            "Revised answer \\boxed{16}."
        )

        self.assertEqual(
            extract_agent_answer(text),
            Decimal("16"),
        )

    def test_agent_falls_back_to_first_gsm8k_marker(self):
        text = "Answer #### 16. Another marker #### 20."

        self.assertEqual(
            extract_agent_answer(text),
            Decimal("16"),
        )

    def test_token_counting_independent_of_ground_truth(self):
        data = {
            "metadata": {
                "question_limit": 1,
                "simulated": True,
            },
            "questions": [
                {
                    "ground_truth": "unparseable",
                    "responses": [
                        {
                            "agent_id": 1,
                            "round": 1,
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                        }
                    ],
                }
            ],
        }

        result = summarize_log(data)

        self.assertEqual(result["unparseable_ground_truths"], 1)
        self.assertEqual(result["prompt_tokens_total_observed"], 10)
        self.assertEqual(result["completion_tokens_total_observed"], 5)
        self.assertEqual(result["total_tokens_observed"], 15)
        self.assertEqual(result["total_token_coverage"], 1.0)

    def test_null_token_counts_have_zero_coverage(self):
        data = {
            "metadata": {
                "question_limit": 1,
                "simulated": True,
            },
            "questions": [
                {
                    "ground_truth_answer": "16",
                    "responses": [
                        {
                            "agent_id": 1,
                            "round": 1,
                            "final_answer": "16",
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "total_tokens": None,
                        }
                    ],
                }
            ],
        }

        result = summarize_log(data)

        self.assertEqual(result["prompt_token_coverage"], 0.0)
        self.assertEqual(result["completion_token_coverage"], 0.0)
        self.assertEqual(result["total_token_coverage"], 0.0)

    def test_simulated_run_is_not_reportable(self):
        data = {
            "metadata": {
                "question_limit": 1,
                "simulated": True,
            },
            "questions": [
                {
                    "ground_truth_answer": "16",
                    "responses": [],
                }
            ],
        }

        result = summarize_log(data)

        self.assertFalse(result["reportable_real_run"])

    def test_incomplete_run_is_not_reportable(self):
        data = {
            "metadata": {
                "question_limit": 100,
                "simulated": False,
            },
            "questions": [
                {
                    "ground_truth_answer": "16",
                    "responses": [],
                }
            ],
        }

        result = summarize_log(data)

        self.assertFalse(result["reportable_real_run"])

    def test_complete_real_run_is_reportable(self):
        data = {
            "metadata": {
                "question_limit": 1,
                "simulated": False,
            },
            "questions": [
                {
                    "ground_truth_answer": "16",
                    "responses": [],
                }
            ],
        }

        result = summarize_log(data)

        self.assertTrue(result["reportable_real_run"])


if __name__ == "__main__":
    unittest.main()
