"""Counterfactual controls for command prefixes and serialized residual updates."""

from unittest import TestCase

import numpy as np

import dense_scale_command_report as r

d = r.d
tr = d.tr
p = tr.p


class Commands(TestCase):
    def test_verified_targets(self):
        from collections import Counter

        kinds = Counter()
        for i, q in p.chosen():
            cmd = p.command(q).split()
            self.assertEqual(cmd[0], q["gold"])
            self.assertEqual(len(cmd), 2 if cmd[0] in ("WEB", "FACT") else 3)
            self.assertIn(cmd[1], q["user"])
            if len(cmd) == 3:
                self.assertIn(cmd[2], q["user"])
                self.assertRaises(
                    ValueError,
                    p.command,
                    {**q, "gold": ("NO" if cmd[0] == "YES" else "YES")},
                )
            kinds[cmd[0], i < 384] += 1
        self.assertEqual(
            kinds,
            Counter(
                {
                    (tag, train): (24 if train else 12)
                    for tag in p.TAGS
                    for train in (True, False)
                }
            ),
        )

    def test_prefix_roles(self):
        commands = [
            {
                "name": i,
                "form": 0,
                "kind": "FACT",
                "index": i,
                "ids": [*p.s.WORDS["FACT"], 462, p.EOS],
            }
            for i in (0, 1, 12)
        ]
        seq = tr.offsets(commands)
        self.assertEqual([v[4] for v in seq[:4]], list(tr.SECTIONS))
        self.assertEqual(tr.partners(seq[:8]), [4, 5, 6, 7, 0, 1, 2, 3])
        self.assertRaises(ValueError, tr.partners, seq)
        self.assertRaises(ValueError, tr.partners, seq[:7])
        winners = [v[5] for v in seq]
        winners[1] = -1
        by, full = r.frozen(seq, winners, True)
        self.assertEqual(by["opening"], (2, 2))
        self.assertEqual(by["verb"], (2, 1))
        self.assertEqual(by["all"], (8, 7))
        self.assertEqual(full, {1})
        self.assertEqual(r.frozen(seq, winners, False)[1], {12})
        self.assertRaises(ValueError, r.frozen, seq, winners[:-1], True)

    def test_protected_solution(self):
        rng = np.random.default_rng(321)
        terms = [
            (i, 0, "FACT", j, "opening" if j == 0 else "argument", j, i)
            for i in range(4)
            for j in range(4)
        ]
        raw = rng.normal(size=(len(terms), 36))
        old, goal = rng.normal(size=(2, len(raw), 9))
        guard = rng.normal(size=(5, 36))
        basis, values = d.solve(raw, old, goal, guard, terms, rank=9)
        self.assertEqual(set(values), set(d.ARMS))
        for m, arr in values.items():
            np.testing.assert_allclose(guard @ arr, 0, atol=1e-10)
            if m == d.NULL:
                np.testing.assert_array_equal(arr, 0)
        error = goal - old

        def loss(m):
            return np.linalg.norm(error - raw @ values[m] @ basis)

        self.assertLess(loss(d.ALL), loss(d.OPEN))
        self.assertLess(loss(d.ALL), loss(d.WRONG))
        self.assertLess(loss(d.ALL), loss(d.NULL))
        self.assertRaises(
            ValueError, d.solve, raw, old, goal, guard, [(12, *t[1:]) for t in terms], 9
        )

    def test_schedule(self):
        capture = list(tr.jobs())
        self.assertEqual(len(capture), 4)
        self.assertTrue(all(item.marker in d.job().requires for item in capture[1:]))
        self.assertEqual(tr.N, 1260)
        self.assertLessEqual(tr.N + len(tr.DUP), 1536)
        proofs = set()
        for name in r.trial.MODES:
            jobs = list(r.trial.jobs(name))
            self.assertEqual(len(jobs), len(d.ARMS) + 1)
            self.assertTrue(all(d.READY in job.requires for job in jobs))
            self.assertTrue(all(item.marker in jobs[-1].requires for item in jobs[:-1]))
            proofs.update(item.marker for item in jobs)
        self.assertEqual(len(proofs), 20)

    def test_identical_teacher_successes(self):
        import dense_scale_teacher_retention as ledger

        def successes(right, reversal, both, full):
            return (
                None,
                dict(
                    zip(
                        ("answer", "reversal", "both", "complete"),
                        (right, reversal, both, full),
                        strict=True,
                    )
                ),
            )

        gold = successes({1, 2, 3}, {1, 2}, {1}, {5})
        base = successes({1, 2, 4}, set(), set(), set())
        edit = successes({2, 3, 5}, {2}, {3}, {5})
        self.assertEqual(
            ledger.compare(gold, base, edit), [3, 2, 1, 1, 1, 1, 2, 1, 1, 0, 1, 1]
        )

    def test_selector_ceiling(self):
        import dense_scale_selection as s

        left = {("case", "word", 0, 0)}
        right = {("case", "word", 0, 1)}
        target = s.close(left | right)
        configs = {
            k: s.close(v)
            for k, v in zip(s.ARMS, [left, left, right, right, set()], strict=True)
        }
        summary = s.bounds(target, configs)
        self.assertEqual(summary["answer"], [2, 0, 1, 0, 2, 2, 0])
        self.assertEqual(summary["reversal"], [1, 0, 0, 0, 0, 1, 0])
        configs[s.ARMS[-1]] = target
        self.assertEqual(s.bounds(target, configs)["reversal"], [1, 0, 1, 1, 1, 1, 0])
        del configs[s.ARMS[-1]]
        self.assertRaises(ValueError, s.bounds, target, configs)
