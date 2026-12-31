"""Physical budgets, rollback, duplicate handling and offline scheduling."""

import unittest

import dense_card_panel as panel
import dense_number_report as report
from test_dense_card_numbers import sample, simulate

actions = panel.numeric
p = actions.pack
n, u = p.n, p.u
BASE = [4, 5, 8, 17, 21, 22]


class Exports(unittest.TestCase):
    def test_duplicate_ownership(self):
        pairs = list(n.candidates(BASE).values())
        cohorts = [sorted(BASE + pair) for pair in pairs]
        originals = dict(zip(u.ARMS, cohorts[:4], strict=True))
        proposed = {
            n.SIGN: cohorts[4],
            n.WORST: cohorts[0],
            n.LOW: cohorts[4],
        }
        self.assertEqual(
            p.placements(BASE, originals, proposed),
            {n.SIGN: n.SIGN, n.WORST: u.UNION, n.LOW: n.SIGN},
        )
        self.assertEqual(
            len(
                {
                    tuple(u.shape(w)[k] for k in ("parameters", "payload"))
                    for w in cohorts
                }
            ),
            1,
        )
        proposed[n.LOW] = cohorts[0][1:]
        with self.assertRaises(ValueError):
            p.placements(BASE, originals, proposed)
        with self.assertRaises(ValueError):
            p.paths("foreign")

    def test_rollback(self):
        a, b = simulate(sample()), simulate(sample(), bias=2)
        aliases = {n.WORST: u.UNION, n.LOW: n.SIGN}
        data = dict.fromkeys(p.ORDER, a)
        p.validate(data, a, aliases)
        for k in (u.D, n.WORST, n.SIGN):
            with self.assertRaises(ValueError):
                p.validate({**data, k: b}, a, aliases)
        del data[n.SIGN]
        with self.assertRaises(ValueError):
            p.validate(data, a, aliases)

    def test_boundary_cases_and_paired_turnover(self):
        self.assertEqual(
            [report.kind(v, 7.2) for v in (7.1, 7.2, 7.3, 6.9)],
            ["below", "tie", "above", "whole"],
        )
        g = report.e.g

        def pairs(a, b):
            return {
                (label, (who, "test", direction))
                for label, who in [("Search A", a), ("Search B", b)]
                if who
                for direction in (True, False)
            }

        left, right = g.t.task.book.TOPICS[0], g.book.TOPICS[0]
        ref = {"search": pairs(left, right)}
        records = {
            (name, report.e.STATIC): ({"search": keys}, None)
            for name, keys in (
                (n.WORST, pairs(left, right)),
                (u.UNION, pairs(None, right)),
            )
        }
        lines = report.pair_turnover(records, [ref, ref])
        self.assertTrue(
            any("worst | union | 768 | 2 | 1 | 1 | 0 | 1 |" in line for line in lines)
        )

    def test_new_jobs(self):
        batch = [*p.jobs(), *actions.jobs(), *panel.number_jobs()]
        self.assertEqual(len({w.marker for w in batch}), 12)
        self.assertEqual(len({w.key for w in batch}), 12)
        self.assertIn(n.FIT, batch[0].requires)
        self.assertIn(n.TEST, batch[1].requires)
        for j, method in enumerate(n.METHODS):
            self.assertIn(p.TEST, batch[2 + j].requires)
            self.assertIn(batch[2 + j].marker, batch[5 + j].requires)
            self.assertIn(batch[2 + j].marker, batch[8 + j].requires)
            self.assertIn(panel.marker(method), batch[-1].requires)
            self.assertEqual(panel.catalog(method), (actions, method))
        self.assertEqual(panel.catalog(panel.REOPEN), (actions.e, u.D))
        self.assertFalse(set(panel.ORDER) & set(panel.NUMERIC))
