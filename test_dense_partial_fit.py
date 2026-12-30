"""Check causal boundaries, supervision masks and equal-effort controls."""

import unittest
from collections import Counter
from unittest.mock import patch

import dense_partial_fit as z

t = z.t


class Partial(unittest.TestCase):
    def test_design(self):
        cases = t.samples(7703)
        for delta in (1, -1):
            goal, donor = z.design(delta, z.SWAP)
            wrong, sources = z.design(delta, z.WRONG)
            same, matched = z.design(delta, z.SELF)
            self.assertEqual(goal, wrong)
            self.assertEqual(same, list(range(6)))
            self.assertEqual(z.design(delta, z.ORACLE), (goal, donor))
            for j in range(0, t.N, 6):
                group = cases[j : j + 6]
                for i, q in enumerate(group):
                    self.assertNotEqual(q.suffix, group[donor[i]].suffix)
                    self.assertEqual(q.suffix, group[goal[i]].suffix)
                    self.assertEqual(q.prefix, group[matched[i]].prefix)
                    self.assertEqual(group[goal[i]].prefix, group[donor[i]].prefix)
                    self.assertNotEqual(group[goal[i]].prefix, group[sources[i]].prefix)
                    self.assertNotEqual(group[goal[i]].answer, group[donor[i]].answer)
        self.assertEqual(
            Counter(z.program()),
            Counter((i, delta) for i in range(16) for delta in (-1, 1)),
        )

    def test_mask(self):
        rows = [([i], 0, [i + 10, 2]) for i in range(6)]
        for mode in z.ARMS[1:]:
            goal, _ = z.design(1, mode)
            ex, weights = z.pairs(rows, goal, [False] + [True] * 5)
            self.assertEqual(len(ex), 12)
            self.assertEqual(sum(weights), 10)
            self.assertFalse(any(10 in y for x, y in ex))
            self.assertEqual([x for x, _ in ex[:6]], [x for x, _ in ex[6:]])
            self.assertEqual([x[-3:] for x, _ in ex], [z.END] * 12)

    def test_exchange(self):
        import torch

        torch.manual_seed(89)
        pos = [1, 2, 3, 1, 2, 4]
        _, donor = z.design(1, z.SWAP)
        h = torch.randn(12, 8, 17, requires_grad=True)
        raw = torch.randn(17, 3, requires_grad=True)
        axes = z.orthogonal(raw)
        new, shift = z.displacement(h, pos, donor, axes)
        self.assertTrue(torch.equal(h[:6], new[:6]))
        for i, d in enumerate(donor):
            old = h[i + 6]
            row = new[i + 6]
            self.assertTrue(torch.equal(old[: pos[i]], row[: pos[i]]))
            self.assertTrue(torch.equal(old[pos[i] + 1 :], row[pos[i] + 1 :]))
            self.assertTrue(
                torch.allclose(row[pos[i]] @ axes, h[d, pos[d]] @ axes, atol=1e-5)
            )
        noise = torch.randn_like(shift)
        _, randomized = z.displacement(h, pos, donor, axes, noise)
        self.assertTrue(torch.allclose(randomized.norm(dim=1), shift.norm(dim=1)))
        new[6:].square().sum().backward()
        self.assertGreater(raw.grad.norm().item(), 0)
        for i, d in enumerate(donor):
            self.assertGreater(h.grad[d, pos[d]].norm().item(), 0)
            self.assertEqual(h.grad[d, pos[d] + 1 :].norm().item(), 0)

    def test_teacher_verification(self):
        qs = t.samples(9124)
        rows = [[q.uid, q.answer, 20, True] for q in qs]
        rows[0][1] = ""
        rows[0][3] = False
        data = {
            "rows": rows,
            "calls": [[0.1, [[20, "native"]] * 16] for _ in range(14)],
        }
        with (
            patch.object(t, "teacher_plan", return_value={}),
            patch.object(t.c, "load", return_value=data),
        ):
            self.assertEqual(sum(t.teacher((qs, None, None))), 223)
            rows[0][1] = qs[0].answer
            self.assertRaises(ValueError, t.teacher, (qs, None, None))

    def test_dependencies(self):
        ready, teacher = t.jobs()
        smoke, train = z.jobs()
        self.assertIn(ready.marker, teacher.requires)
        self.assertIn(smoke.marker, train.requires)
        self.assertIn(teacher.marker, train.requires)
        self.assertNotIn(teacher.marker, smoke.requires)
