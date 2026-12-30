import unittest
from unittest.mock import patch

import dense_alias_trial as trial

s = trial.s


class Aliases(unittest.TestCase):
    def test_bijection(self):
        u = (
            ("A", "Bee", "C", "D"),
            2,
            (
                "The holder is not one of [Bee, A].",
                "The holder is one of [C].",
                "The holder is one of [D].",
                "The holder is one of [A, C].",
            ),
        )
        v = s.substitute(u, ("Bee", "A", "Ce", "De"))
        self.assertEqual(s.signs(u), s.signs(v))
        self.assertEqual(u, s.substitute(v, u[0]))
        self.assertEqual(v, s.a.parse(s.render(v, "name")))
        with self.assertRaises(ValueError):
            s.substitute(u, ("A", "B", "A", "C"))

    def test_design(self):
        with (
            patch.object(s.r, "inputs", return_value=[]),
            patch.object(s.a.t, "rows", return_value=[]),
        ):
            s.catalog.cache_clear()
            universe = s.catalog()
            s.catalog.cache_clear()
        self.assertGreaterEqual(
            len({u for d in universe.values() for u, v in d if u == v}), 17
        )
        by_shape = {}
        for needs, records in universe.items():
            for (u, v), rule in records.items():
                if u == v:
                    by_shape[u] = (needs, rule)
        sample = {k: {} for k in s.g.COUNTS}
        for shape, (pair, rule) in list(by_shape.items())[:17]:
            sample[pair][shape, shape] = rule
        with (
            patch.object(s, "catalog", return_value=sample),
            patch.object(s.a, "train", return_value=([], [])),
        ):
            one = s.panel(5311)
            self.assertEqual(len(one), 136)
            self.assertEqual(one, s.panel(5311))
            self.assertNotEqual(one, s.panel(5312))
            for l, n in zip(one[::2], one[1::2], strict=True):
                x, y = s.a.parse(l[1]), s.a.parse(n[1])
                self.assertEqual(x[0].index(l[2]), y[0].index(n[2]))
                self.assertEqual(s.substitute(x, s.ALIASES), s.substitute(y, s.ALIASES))

    def test_controls(self):
        self.assertEqual(len(set(trial.ORDER)), 7)
        jobs = [*trial.direct.jobs(), *trial.jobs()]
        self.assertEqual(len({x.key for x in jobs}), len(jobs))
        self.assertEqual(len({x.marker for x in jobs}), len(jobs))
        for b, a in zip(jobs[1:], jobs[:-1], strict=True):
            self.assertIn(a.marker, b.requires)
