"""The candidate contrast is defined at a shared, causally valid prefix."""

import re
import unittest

import torch

from binding_forms import rendered
from binding_margin import (
    LIMIT,
    anchors,
    contrasts,
    fit,
    goal_vectors,
    measures,
    split_pairs,
)
from operands import questions


class ContrastTests(unittest.TestCase):
    def test_variant_preserves_triples_and_comparisons(self):
        qs = questions("fit")
        new = rendered()
        self.assertEqual(len({q.prompt for q in new}), 384)
        self.assertEqual(list(contrasts(qs)), list(contrasts(new)))
        for i, (x, y) in enumerate(zip(qs, new, strict=True)):
            self.assertEqual((x.uid, x.answer, x.domain), (y.uid, y.answer, y.domain))
            nums = re.findall(r"\d+", x.prompt)
            if (i // 6) & 8:
                nums[1:] = nums[1:][::-1]
            self.assertEqual(nums, re.findall(r"\d+", y.prompt))
            action = (
                "Ship ",
                "The baker fills ",
                "The manager gives ",
                "The club funds ",
            )[i // 96]
            self.assertEqual(
                y.prompt.index(action)
                < y.prompt.index(nums[1], y.prompt.index(nums[0]) + 2),
                bool((i // 6) & 4),
            )

    def test_pairs_only_compare_shared_digits(self):
        for tag in ("fit", "replicate"):
            qs = questions(tag)
            rows = list(contrasts(qs))
            self.assertEqual(len(rows), 2 * len(qs))
            for (i, p, a, b), (j, q, c, d) in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(i // 6, j // 6)
                self.assertEqual(i % 2, j % 2)
                self.assertNotEqual(qs[i].domain, qs[j].domain)
                self.assertEqual((q, c, d), (p, b, a))
                self.assertNotEqual(a, b)
                self.assertEqual(qs[i].answer[:p], qs[j].answer[:p])
                self.assertEqual(int(qs[i].answer[p]), a)
                self.assertEqual(int(qs[j].answer[p]), b)
            self.assertTrue(any(p == 1 for _, p, _, _ in rows))

    def test_control_matches_columns_and_does_not_leave_a_row_in_place(self):
        inputs = torch.arange(768, dtype=torch.float)
        test = goal_vectors(inputs)
        self.assertTrue(torch.equal(test["paired"], inputs))
        self.assertFalse((test["relabel"] == inputs).any())
        self.assertTrue(
            torch.equal(test["relabel"].view(-1, 6).sort(0).values, inputs.view(-1, 6))
        )

    def test_against_preservation_and_pair_invariances(self):
        x = torch.tensor(
            [[1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [0.0, 1.0, 1.0], [0.0, 1.0, -1.0]]
        )
        y = torch.tensor([1.0, 1.0, 1.0, 1.0])
        (matched, desired), (bias, offset) = split_pairs(x, y)
        self.assertTrue(torch.equal(matched[:, -1], torch.zeros(2)))
        self.assertTrue(torch.equal(bias[:, -1], torch.ones(2)))
        self.assertTrue(torch.equal(desired, torch.ones(2)))
        self.assertTrue(torch.equal(offset, torch.zeros(2)))
        raw = fit(x, y, [])
        torch.testing.assert_close(raw.norm(), raw.new_tensor(LIMIT))
        with self.assertRaises(ValueError):
            fit(x[:-1], y[:-1], [])
        # Clip neither control by choosing a diagonal subspace spread across heads.
        x = x.repeat(1, 4)
        keep = torch.zeros_like(x)
        keep[:, ::3] = 1
        base = fit(x, y, [])
        result = fit(x, y, [keep])
        self.assertLess((keep.double() @ result).norm(), (keep.double() @ base).norm())
        torch.testing.assert_close(result.norm(), base.norm())
        torch.testing.assert_close(result, fit(x[[1, 0, 3, 2]], y, [keep]))

    def test_reject_singular_and_count_stable_pairs(self):
        with self.assertRaises(ValueError):
            fit(torch.zeros(2, 8), torch.ones(2), [])
        v = torch.ones(24)
        v[1] = 0
        v[8] = -2
        self.assertEqual(measures(v)["both"], [3, 3, 4])
        self.assertEqual(measures(v)["all"], 2)

    def test_anchor_set_is_fixed(self):
        prior = anchors()
        self.assertEqual(
            {k: len(v) for k, v in prior.items()},
            {"route": 96, "archive": 96, "inventory": 128},
        )
        self.assertEqual(prior, anchors())
        self.assertTrue(all(row["gold"] for items in prior.values() for row in items))
