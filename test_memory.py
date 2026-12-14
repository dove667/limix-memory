"""Small CPU checks for evidence isolation and retrieval metrics."""

import unittest

import numpy as np

from evaluate import metrics
from memory import features


class RetrievalTest(unittest.TestCase):
    def test_metadata_cannot_change_features(self):
        sessions = [
            [{"role": "user", "content": "My cat is called Peach."}],
            [{"role": "assistant", "content": "Good morning!"}],
        ]
        question = "What's my cat called?"
        rows = features(question, sessions)
        sessions[1][0]["has_answer"] = True
        np.testing.assert_array_equal(rows, features(question, sessions))
        self.assertGreater(rows[0, 0], rows[1, 0])

    def test_recall_is_per_question(self):
        # First question finds one of two sessions. Second finds its only one.
        scores = np.array([6, 5, 4, 3, 2, 1, 0.1, 0.2])
        labels = np.array([0, 1, 0, 0, 0, 1, 1, 0])
        self.assertEqual(
            metrics(scores, labels, [6, 2]),
            {"recall@5": 0.75, "all@5": 0.5, "mrr": 0.5},
        )


if __name__ == "__main__":
    unittest.main()
