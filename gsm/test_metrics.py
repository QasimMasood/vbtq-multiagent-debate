
import unittest

from metrics import extract_number, is_correct, majority_answer, summarize_log


class TestMetrics(unittest.TestCase):

    def test_extract_boxed_answer(self):
        self.assertEqual(extract_number(r"\boxed{16}"), 16)

    def test_extract_gsm8k_ground_truth(self):
        self.assertEqual(extract_number("Working shown here.\n#### 16"), 16)

    def test_correct_numerical_answer(self):
        self.assertTrue(is_correct(r"\boxed{16}", "#### 16"))

    def test_incorrect_numerical_answer(self):
        self.assertFalse(is_correct(r"\boxed{20}", "#### 16"))

    def test_strict_majority(self):
        self.assertEqual(
            majority_answer(
                [r"\boxed{16}", r"\boxed{16}", r"\boxed{20}"]
            ),
            16,
        )

    def test_no_majority(self):
        self.assertIsNone(
            majority_answer(
                [r"\boxed{16}", r"\boxed{20}", r"\boxed{24}"]
            )
        )

    def test_unparseable_answer_does_not_create_majority(self):
        self.assertIsNone(
            majority_answer([r"\boxed{16}", "I don't know", r"\boxed{20}"])
        )

    def test_existing_generator_format(self):
        sample_log = {
            "Question A": {
                "ground_truth": "Work shown\n#### 16",
                "answers_by_round": [
                    {
                        "agent_1": r"\boxed{16}",
                        "agent_2": r"\boxed{16}",
                        "agent_3": r"\boxed{20}",
                    }
                ],
                "conversations": [],
            }
        }

        summary = summarize_log(sample_log)

        self.assertEqual(summary["questions_evaluated"], 1)
        self.assertEqual(summary["correct_questions"], 1)
        self.assertEqual(summary["majority_answer_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
