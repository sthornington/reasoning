"""Controls for applicability edits, counterfactual pairing and teacher transfer."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from condition_edit import loss, targets
from condition_map import contrast
from condition_report import score, winner_pairs
from condition_study import (
    ARMS,
    GAINS,
    SETS,
    SIZE,
    edited,
    edits,
    evaluate,
    file,
    panel,
    source,
)
from condition_transfer import GRAFTS, compose
from evidence_policy import ACTIONS, all_sets
from width_study import SEEDS


def perfect(split):
    return [{"uid": q.uid, "text": q.gold, "done": True} for q in panel(split)]


class ConditionTests(unittest.TestCase):
    def test_unseen_balanced_grids(self):
        names = {q.name for items in all_sets().values() for q in items}
        vocab = set()
        for split, (count, _, *pairs) in SETS.items():
            examples = panel(split)
            self.assertEqual(len({q.uid for q in examples}), count * SIZE)
            self.assertEqual(len({q.user for q in examples}), count * SIZE)
            for pair in pairs:
                self.assertFalse(vocab.intersection(pair))
                vocab.update(pair)
            for j in range(0, len(examples), SIZE):
                grid = examples[j : j + SIZE]
                self.assertEqual({q.name for q in grid}, {grid[0].name})
                self.assertNotIn(grid[0].name, names)
                names.add(grid[0].name)
                self.assertEqual(sorted(q.gold[0] for q in grid), sorted(ACTIONS * 4))
                for k, q in enumerate(grid):
                    if q.gold[0] in "AB":
                        self.assertNotEqual(grid[k ^ 4].gold[0], q.gold[0])
                        self.assertEqual(grid[k ^ 8].gold, q.gold)
                    else:
                        self.assertEqual(grid[k ^ 4].gold, q.gold)
                        self.assertNotEqual(grid[k ^ 8].gold[0], q.gold[0])
                    self.assertEqual(grid[k ^ 3].gold, q.gold)
                    for f in (1, 2, 4, 8):
                        self.assertEqual(
                            sum(
                                x != y
                                for x, y in zip(
                                    q.user.split(),
                                    grid[k ^ f].user.split(),
                                    strict=True,
                                )
                            ),
                            1,
                        )

    def test_diagonal_ignores_word_bias(self):
        import torch

        z = torch.zeros(2, 2, 2, 2, 2, 4)
        z[:, :, :, 0, :, :2] += 5
        z[:, :, :, :, 1, :2] -= 9
        torch.testing.assert_close(contrast(z.reshape(-1, 4)), torch.zeros(2, 2))
        z[:, 1, :, 0, 0, :2] += 3
        z[:, 1, :, 1, 1, :2] += 3
        torch.testing.assert_close(
            contrast(z.reshape(-1, 4)), torch.tensor([[0.0, 3.0], [0.0, 3.0]])
        )
        with self.assertRaises(ValueError):
            contrast(torch.zeros(17, 4))

    def test_same_prompts_keep_teacher_errors(self):
        a, b = perfect("fit"), perfect("fit")
        a[0]["done"] = False
        b[1]["text"] = "Invalid"
        b[2]["text"] = "B 123"
        y = targets(a, b)
        self.assertEqual(y["mentor"], y["random"])
        for labels in y.values():
            self.assertEqual(labels[:2], [-1, -1])
        self.assertNotEqual(y["mentor"][2], y["oracle"][2])
        self.assertEqual(y["direct"], y["oracle"])
        with self.assertRaises(ValueError):
            targets(a, b[::-1])
        with self.assertRaises(ValueError):
            targets(perfect("test"), perfect("test"))

    def test_masked_action_gradients(self):
        import torch

        z = torch.zeros(3, 4, requires_grad=True)
        y = torch.tensor([-1, 3, 1])
        loss(z, y, z.detach()).backward()
        self.assertEqual(z.grad[0].abs().max().item(), 0)
        self.assertTrue(z.grad[1, 3] < 0)
        self.assertTrue(z.grad[2, 1] < 0)

    def test_exact_scores_require_citations_and_done(self):
        rows = perfect("test")
        self.assertEqual(len(score(rows)[-1]), 24)
        rows[0]["text"] = rows[0]["text"][0]
        rows[1]["text"] = "A 123"
        rows[16]["done"] = False
        _, claims, cuts, items, groups = score(rows)
        self.assertEqual((claims, cuts, len(items), len(groups)), (1, 1, 381, 22))
        with self.assertRaises(ValueError):
            score(rows[::-1])

    def test_reversal_requires_both_commands_and_citations(self):
        rows = perfect("test")
        self.assertEqual(winner_pairs("test", rows)[1], [96, 96, 0, 0, 96, 96])
        for j, q in enumerate(panel("test")):
            if q.role in ("closed", "read"):
                rows[j]["text"] = "A" + q.gold[1:]
        self.assertEqual(winner_pairs("test", rows)[1], [96, 0, 96, 0, 192, 96])
        rows = perfect("test")
        rows[0]["text"] = rows[0]["text"][0]
        rows[1]["done"] = False
        self.assertEqual(winner_pairs("test", rows)[1], [96, 95, 0, 0, 96, 95])
        with self.assertRaises(ValueError):
            winner_pairs("test", rows[::-1])

    def test_resume_checks_identities_and_order(self):
        class Stub:
            calls = 0

            def generate(self, prompts, limit):
                self.calls += 1
                if self.calls == 2:
                    raise InterruptedError()
                return [("hidden", limit, False)] * len(prompts)

        fake = Stub()
        with TemporaryDirectory() as d, patch("condition_study.ROOT", Path(d)):
            args = (fake, "teacher", "rev", "fit", "deliberating")
            with self.assertRaises(InterruptedError):
                evaluate(*args)
            data = evaluate(*args)
            self.assertEqual(fake.calls, 12)
            self.assertTrue(all(x["text"] == "" for x in data["rows"]))
            with self.assertRaises(ValueError):
                evaluate(fake, "teacher", "changed", "fit", "deliberating")

    def test_transplant_preserves_shared_columns_and_checks_donor(self):
        import torch

        base = torch.arange(12, dtype=torch.float32).reshape(2, 6)
        donor = base.clone()
        donor[:, 2:4] += 3
        ones = torch.ones(3)
        self.assertTrue(torch.equal(compose(base, donor, [1], ones, 2), donor))
        gain = torch.tensor([1.2, 0.8, 1.0])
        expected = base * gain.repeat_interleave(2)
        expected[:, 2:4] += 3
        torch.testing.assert_close(compose(base, donor, [1], gain, 2), expected)
        with self.assertRaises(ValueError):
            compose(base, donor, [2], gain, 2)
        with self.assertRaises(ValueError):
            compose(base, base, [1], ones, 2)
        with self.assertRaises(ValueError):
            compose(base[:, :4], donor, [1], ones, 2)

    def test_queue_training_has_no_test_dependency(self):
        from campaign import plan
        from policy_public import models

        jobs = list(plan())
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        for seed in SEEDS:
            self.assertIn(source(seed), models(seed))
            for arm in ARMS:
                self.assertIn(edited(seed, arm), models(seed))
                train, evaluation, public = list(edits(seed, (arm,)))
                for task in (train, evaluation, public):
                    self.assertIn(task, jobs)
                self.assertIn(train.marker, evaluation.requires)
                self.assertNotIn(
                    file("teacher", "test", "deliberating"), train.requires
                )
                for mode in ("direct", "deliberating"):
                    self.assertEqual(
                        file("teacher", "fit", mode) in train.requires,
                        arm not in GAINS and arm not in GRAFTS,
                    )
