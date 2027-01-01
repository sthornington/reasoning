"""Hold the name, evidence, answer and comparison fixed when crossing presentations."""

from itertools import pairwise
from unittest import TestCase
from unittest.mock import patch

import dense_three_after_report as outcome
import dense_three_factorial_report as r

f = r.fit
z = r.trial
data = z.data


class Factorial(TestCase):
    def test_subjects(self):
        d = data.d
        first = [f"Other{i}" for i in range(d.TRAIN)]
        names = [f"New{i}" for i in range(12)]
        with (
            patch.object(d, "checked", return_value={"names": first}),
            patch.object(data, "exclude", return_value=set()),
        ):
            qs = data.questions(names)
            with self.assertRaises(ValueError):
                data.questions(names[:-1] + [names[0]])
        self.assertEqual(len(qs), 960)
        for k in range(data.COUNT):
            group = qs[k :: data.COUNT]
            self.assertEqual(len({x["gold"] for x in group}), 1)
            self.assertEqual(len({x["user"] for x in group}), 4)
            self.assertEqual(len({x["system"] for x in group}), 2)
            for left, right in (group[:2], group[2:]):
                self.assertEqual(
                    left["user"].split("\n")[1:], right["user"].split("\n")[1:]
                )
            self.assertNotIn("magnitude", group[-1]["system"] + group[-1]["user"])
        all_hits = set(range(960))
        lines = r.tally(
            {
                r.TEACHER: all_hits,
                f.DATE: all_hits - {0, 10},
                f.PHASE: all_hits - {0, 1},
            },
            qs,
        )
        self.assertIn("| 120B | 240 | 36 | 36 | 48 | 120 |", lines)
        self.assertIn("| phase | Quake first | 238 | 2 | 1 | 1 |", lines)
        self.assertIn("| phase | All eight | 118 | 2 | 0 | 1 |", lines)

    def test_pairs(self):
        cases = set(range(data.N))

        def paired():
            return r.complete(set.intersection(*r.cells(cases)))

        self.assertEqual(len(paired()), 120)
        for i, n in ((239, 119), (229, 119), (719, 119), (720, 118), (730, 118)):
            cases.remove(i)
            self.assertEqual(len(paired()), n)
        self.assertEqual(r.overlaps({1, 2}, {2, 3}, {1, 3, 4}), [1, 2, 1, 1])

    def test_chain(self):
        jobs = list(z.jobs())
        self.assertEqual(len(jobs), len(z.ORDER) + 1)
        self.assertIn(f.READY, data.job().requires)
        self.assertIn(data.READY, jobs[0].requires)
        self.assertEqual(jobs[-1].marker, z.DEST)
        self.assertEqual(jobs[-2].marker, z.marker(f.RESET))
        self.assertEqual(jobs[0].marker, z.marker(z.previous.JOINT))
        for a, b in pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertEqual(z.reference().N, data.N)
        self.assertEqual(z.reference().LIMIT, 24)

    def test_reached(self):
        win = outcome.Final((1, 2), (3,), (True, True, True))
        wrong = outcome.Final((1, 2), (4,), (True, False, True))
        bad = outcome.Final((1, 2), (5,), ())
        old = {0: win, 1: wrong, 2: bad, 3: win}
        new = {0: wrong, 1: win, 2: bad, 4: win, 5: bad}
        self.assertEqual(outcome.difference(old, new), [5, 3, 2, 1, 2, 2, 1, 1, 1, 1])
        self.assertEqual(outcome.parsed(new, set(new)), [5, 3, 3, 2, 3, 2])
        new[0] = new[0]._replace(prompt=(9,))
        with self.assertRaises(ValueError):
            outcome.difference(old, new)
