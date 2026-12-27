import unittest
from unittest.mock import patch

import numpy as np

import route_revision as v
import trained_deploy as deploy
import trained_order as t
from trained_report import overlap


class TrainedSorting(unittest.TestCase):
    def test_repeated_source_verification(self):
        a, b = {"lineage": [1]}, {"lineage": [2]}
        with patch.object(t, "verified_source", side_effect=[a, a, a, b, b]) as check:
            with t.source_snapshot():
                t.spec()["lineage"].append(3)
                with t.source_snapshot():
                    self.assertEqual(t.spec(), {"lineage": [1]})
            self.assertEqual(check.call_count, 2)
            with (
                self.assertRaisesRegex(ValueError, "source changed"),
                t.source_snapshot(),
            ):
                self.assertEqual(t.spec(), a)
            self.assertEqual(t.spec(), b)
        with self.assertRaisesRegex(RuntimeError, "unrelated"), t.source_snapshot():
            raise RuntimeError("unrelated")
        self.assertIsNone(t._source.get())

    def test_exact_blocks_and_last_group(self):
        rng = np.random.default_rng(5677)
        importance = rng.random(t.f.WIDTH)
        orders = t.orders(importance, 3)
        original = np.arange(t.f.WIDTH)
        self.assertEqual(set(orders), set(t.ARMS))
        for key, permutation in orders.items():
            np.testing.assert_array_equal(permutation.argsort()[permutation], original)
            np.testing.assert_array_equal(permutation, t.orders(importance, 3)[key])
        plain = orders["plain"]
        np.testing.assert_array_equal(plain, original)
        self.assertFalse(np.array_equal(orders["blocks"], original))
        block = orders["blocks"]
        np.testing.assert_array_equal(block % 256, plain % 256)
        np.testing.assert_array_equal(block[-160:], plain[-160:])
        full = block[:-160].reshape(-1, 256)
        self.assertTrue(np.all(np.diff(full) == 1))
        self.assertTrue(np.all(np.diff(importance[orders["energy"]]) <= 0))
        self.assertRaises(ValueError, t.orders, np.full(t.f.WIDTH, np.nan), 3)
        self.assertRaises(ValueError, t.orders, np.zeros(t.f.WIDTH), 3)

    def test_function_and_rollback(self):
        rng = np.random.default_rng(4802)
        gate, up, down = rng.normal(size=(3, 8352, 8))
        x = rng.normal(size=8)
        z = (gate @ x) * (up @ x)
        expected = z @ down
        for order in t.orders(z**2, 4).values():
            got = ((gate[order] @ x) * (up[order] @ x)) @ down[order]
            np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-11)
            np.testing.assert_array_equal(down[order][order.argsort()], down)

    def test_cohort(self):
        import live_reserve as live

        jobs = list(deploy.jobs())
        self.assertEqual(len(jobs), 13)
        self.assertEqual(len({j.key for j in jobs}), 13)
        self.assertEqual(len({j.marker for j in jobs}), 13)
        for key in t.KEYS:
            self.assertEqual(live.portable_format(key), key)
            self.assertEqual(live.STUDENTS[key], t.SOURCE)
            for mode in v.r.MODES:
                trial = next(j for j in jobs if j.marker == v.marker(key, mode))
                self.assertIn(t.DONE, trial.requires)
                self.assertIn(v.marker(t.PARENT, mode), trial.requires)
            self.assertIn(
                v.marker(key, "direct"),
                next(j for j in jobs if j.marker == t.d.trace.tool.done(key)).requires,
            )
        self.assertEqual(overlap({1, 2, 4}, {2, 3}), [1, 2, 1])

    def test_moving_maps(self):
        import re

        import moving_revision as m
        from trained_report import paired_sets, revision_scores

        responses = []
        for i, q in enumerate(m.cases()):
            start, depth = re.search(
                r"Begin on (\w). Where are you immediately after step (\d)", q.prompt
            ).groups()
            early, pos, late = m.LIMITS[i // 12 % 6]
            self.assertEqual(int(depth), early if i % 4 < 2 else late)
            if i % 2:
                original = m.cases()[i - 1].prefix.splitlines()
                self.assertEqual(
                    [
                        j + 1
                        for j, line in enumerate(q.prefix.splitlines())
                        if line != original[j]
                    ],
                    [pos],
                )
            answer = start
            for line in q.prefix.splitlines()[: int(depth)]:
                answer = dict(re.findall(r"([A-Z]) -> ([A-Z])", line))[answer]
            self.assertEqual(q.gold, answer)
            responses.append({"answer": answer, "done": True})
        self.assertEqual(
            revision_scores(responses, m.cases())[0], [288, 0, 72, 72, 72, 24]
        )
        self.assertEqual(paired_sets({0, 2, 4}, {1, 2, 6}, 24)[:5], [1, 2, 2, 1, 1])
        self.assertRaises(ValueError, paired_sets, {72}, set(), 24)

    def test_equivalent_changes(self):
        import matched_positions as m

        qs = m.cases()
        answers = [{"done": True, "answer": q.gold} for q in qs]
        for i in range(0, len(qs), 6):
            a, b, c, d, e, f = qs[i : i + 6]
            self.assertEqual(a.gold, b.gold)
            self.assertEqual(a.gold, c.gold)
            self.assertEqual(e.gold, f.gold)
            self.assertNotEqual(d.gold, e.gold)
            for n, z in enumerate([b, c], 5):
                delta = [
                    j + 1
                    for j, (s, t) in enumerate(
                        zip(a.prefix.splitlines(), z.prefix.splitlines(), strict=True)
                    )
                    if s != t
                ]
                self.assertEqual(delta, [n])
        right, early, late = m.score(answers)
        self.assertEqual((right, len(early & late)), (576, 96))
        answers[5] = {"answer": "", "done": False}
        answers[6] = {"answer": "", "done": False}
        right, early, late = m.score(answers)
        self.assertEqual((right, len(early), len(late)), (574, 95, 94))
        self.assertEqual(early - late, {0})

    def test_independent_budgets(self):
        import moving_revision as m

        direct = list(m.jobs())
        longer = list(m.long_jobs())
        self.assertEqual(
            len({j.marker for j in direct + longer}), len(direct) + len(longer)
        )
        for key in m.KEYS:
            run = next(j for j in longer if j.marker == m.marker(key, m.MODE))
            self.assertIn(m.marker("teacher", m.MODE), run.requires)
            self.assertIn(m.marker(key), run.requires)
            self.assertEqual(run.command[-1], m.MODE)
            self.assertIn(m.LONG, run.requires)

    def test_eos_accounting(self):
        from trained_report import output_tokens

        rows = [{"tokens": 1, "done": True}, {"tokens": 24, "done": False}]
        self.assertEqual(output_tokens("parent-core", rows), 26)
        rows[0]["tokens"] = 2
        self.assertEqual(output_tokens("teacher", rows), 26)
