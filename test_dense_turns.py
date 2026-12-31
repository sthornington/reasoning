from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

import dense_request_report as report
import dense_turn_trial as tr

f = tr.fit
cap = f.cap
cases = cap.cases


class Turns(TestCase):
    @staticmethod
    def fixture():
        def make(i):
            card = (
                "A exhibit. Sample month 2001-05. Catalog card 123."
                if i % 4 == 3
                else "B exhibit. Sample month 2001-05. Catalog card 123."
            )
            lines = ["Exhibit A. Example"]
            if i % 4:
                lines.append(card)
            if i >= 4:
                lines.append("USGS 2001-05. Example")
            return {
                "system": "s",
                "user": "\n".join([*lines, "Next"]),
                "gold": ("YES" if i == 7 else "WEB" if i == 3 else "FACT"),
            }

        return [make(i) for i in range(8)]

    def test_actions_and_aftereffects(self):
        old = self.fixture()
        new = cases.histories(old)
        self.assertEqual([old[i] for i in (0, 3, 4, 7)], new[:4])
        self.assertEqual(
            [q["gold"] for q in new],
            ["FACT", "WEB", "FACT", "YES", "WEB", "FACT", "WEB", "YES"],
        )
        for i in (4, 5, 6):
            self.assertEqual(new[i]["user"].count("Action "), 1)
            self.assertIn("remaining: 1", new[i]["user"])
        self.assertIn("Action FACT A", new[4]["user"])
        self.assertIn("Action WEB 2001-05", new[5]["user"])
        self.assertEqual(new[7]["user"].count("Action "), 2)
        old[4]["user"] = old[4]["user"].replace("2001-05", "2001-01")
        with self.assertRaises(ValueError):
            cases.histories(old)

    def test_tokens_match_original(self):
        qs = cases.histories(self.fixture()) * 12
        now = [
            [
                [1, 17, i, 0, 0, 34, 35, 6566, 1058],
                cases.source.cases.WORDS[q["gold"]][0],
            ]
            for i, q in enumerate(qs)
        ]
        before = [None] * 96
        for i in range(0, 96, 8):
            for j, k in enumerate(cases.SAME):
                before[i + k] = now[i + j]
        cases.check(now, before, qs)
        before[7] = now[7]
        with self.assertRaisesRegex(ValueError, "original"):
            cases.check(now, before, qs)

    @skipUnless(find_spec("numpy"), "needs study environment")
    def test_swap_balances_and_start_is_zero_on_returns(self):
        import numpy as np

        labels = list(f.req.TOOLS) * 36
        rows = [[0] * 8] * 72
        y = f.targets(rows, labels, np.zeros((72, 2)))
        self.assertEqual(y.shape, (72, 3, 2))
        self.assertTrue(np.all(y[:, 0].max(1) == 3))
        self.assertTrue(np.all(y[:, 2].sum(0) == 108))
        self.assertEqual(list(y[:6, 2].argmax(1)), [0, 1, 0, 0, 1, 1])
        self.assertEqual(list(y[:6, 1].max(1)), [3, 3, 3, 0, 0, 0])
        with self.assertRaises(ValueError):
            f.targets(rows, labels[::-1], np.zeros((72, 2)))

    def test_independence_and_order(self):
        trial = tr.trial()
        self.assertIsNot(trial, tr.prior)
        self.assertIs(trial.f, f)
        self.assertIs(f.method().ac, cap.stage())
        self.assertIsNot(f.method().ac, f.req.ac)
        self.assertEqual(f.method().RULES, f.RULES)
        self.assertNotEqual(tr.prior.f.RULES, f.RULES)
        jobs = [
            *cap.jobs(),
            *f.jobs(),
            *(job for panel in (*tr.t.PANELS, tr.PLAY) for job in tr.jobs(panel)),
        ]
        self.assertEqual(len({j.key for j in jobs}), 30)
        self.assertEqual(len({j.marker for j in jobs}), 30)
        order = {j.marker: i for i, j in enumerate(jobs)}
        for i, job in enumerate(jobs):
            self.assertTrue(all(order.get(p, -1) < i for p in job.requires))
        for s in jobs[6:]:
            self.assertIn("dense_turn_trial.py", s.command)
        self.assertIn(f.marker(f.FILES[0]), jobs[6].requires)

    def test_breakdown_of_second_calls(self):
        questions = [
            {"uid": i, "month": "09", "name": "sample", "need": "both"}
            for i in range(96)
        ]
        rows = []
        for q in questions:
            follow = [
                ("web", "09"),
                ("facts", "sample"),
                ("web", "07"),
                ("invalid", ""),
            ][q["uid"] % 4]
            rows.append(
                {"uid": q["uid"], "actions": [("facts", "sample", 1), (*follow, 1)]}
            )
        catalog = {
            "runs": {
                tr.t.e.STATIC: {
                    tr.t.FIRST: {
                        "data": {"first": {"rows": rows}, "second": {"rows": []}}
                    }
                }
            }
        }
        with (
            patch.object(tr.t.e.g.t.task, "panel", return_value=questions),
            patch.object(tr.t.e.g, "panel", return_value=[]),
        ):
            self.assertEqual(report.sequence(catalog), (96, 24, 24, 24, 24))
            rows[0]["actions"][0] = ("facts", "wrong", 1)
            self.assertEqual(report.sequence(catalog), (95, 23, 24, 24, 24))
            rows[1]["uid"] = 3
            with self.assertRaises(ValueError):
                report.sequence(catalog)
