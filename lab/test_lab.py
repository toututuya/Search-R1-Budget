import unittest

import numpy as np

from environment import Episode, tasks
from train import TablePolicy, advantages, evaluate, rollout


class ToolUseLabTests(unittest.TestCase):
    def test_answer_requires_matching_tool_evidence_to_count_as_grounded(self):
        task = tasks("train", 1)[0]
        episode = Episode(task)
        episode.step(3 + task.answer)
        self.assertTrue(episode.correct)
        self.assertFalse(episode.grounded)

        episode = Episode(task)
        episode.step(0)
        episode.step(1 if task.field == "inventory" else 2)
        episode.step(3 + task.answer)
        self.assertTrue(episode.grounded)
        self.assertEqual(episode.calls, 2)

    def test_train_evaluation_titles_and_catalog_ids_are_disjoint(self):
        train, held_out = tasks("train", 128), tasks("evaluation", 128)
        self.assertFalse({task.title for task in train} & {task.title for task in held_out})
        self.assertFalse({task.record for task in train} & {task.record for task in held_out})

    def test_constant_group_has_zero_advantages(self):
        np.testing.assert_array_equal(advantages([1.0, 1.0, 1.0]), np.zeros(3))

    def test_grounded_training_learns_to_search_before_answering(self):
        rng = np.random.default_rng(42)
        policy = TablePolicy()
        train = tasks("train", 256)
        for _ in range(200):
            group = [rollout(policy, train[index], rng) for index in
                     [int(rng.integers(len(train)))] * 12]
            scores = advantages([episode.reward("grounded") for episode, _ in group])
            samples = [(turns, score) for (_, turns), score in zip(group, scores)]
            for _ in range(3):
                policy.update(samples, 0.8, beta=0.02, clip=0.2)
        metrics = evaluate(policy, tasks("evaluation", 128))
        self.assertGreaterEqual(metrics["grounded_success"], 0.95)
        self.assertEqual(metrics["mean_failed_calls"], 0)


if __name__ == "__main__":
    unittest.main()
