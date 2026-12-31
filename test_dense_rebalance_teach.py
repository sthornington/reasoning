import unittest
from itertools import product
from unittest.mock import patch

import dense_rebalance_margin as metrics
import dense_rebalance_teach as teach

t = teach.t


class ReallocationTests(unittest.TestCase):
    def test_margins_distinguish_offset_from_discrimination(self):
        questions, records = [], [None] * 3200
        for i, (identity, step, side, above) in enumerate(
            product(range(8), (-10, -1, 0, 1, 10), (-2, 2), (True, False))
        ):
            questions.append(
                {"identity": identity, "step": step, "side": side, "above": above}
            )
            for j in (0, 1):
                score = 6 if (step >= 0) == above else 4
                records[20 * i + 10 * j] = [2 * i + j, 0, j, 0, 0, 0, 0, 0, score, 0]
        self.assertEqual(metrics.measure(records, questions), (160, 5, 80, 2, 32, 2))
        for key in range(0, 3200, 10):
            records[key][8] = 0
        self.assertEqual(metrics.measure(records, questions), (0, 0, 0, 0, 0, 0))
        records[10][8] = 1
        with self.assertRaisesRegex(ValueError, "continuation"):
            metrics.measure(records, questions)

    def test_reuses_teacher_with_isolated_exports(self):
        original = teach.parent.compact
        seen = set()
        for budget in (23, 16):
            cap, fit, trial, broad = teach.stages(budget)
            self.assertEqual(
                cap.FILES, tuple(f"{a}-{budget}" for a in ("guided", "reverse", "best"))
            )
            self.assertIsNot(cap, original.f.ac)
            self.assertIs(cap.prior, teach.deploy.stages(budget)[0])
            self.assertIs(cap, fit.ac)
            self.assertIs(fit, trial.f)
            self.assertIs(trial, broad.action)
            self.assertIs(broad.base, teach.deploy.stages(budget)[1])
            jobs = [w for phase in teach.METHODS for w in teach.jobs(budget, phase)]
            self.assertEqual(len(jobs), 54)
            by_path = {w.marker: w for w in jobs}
            self.assertEqual(len(jobs), len(by_path))
            self.assertTrue(seen.isdisjoint(by_path))
            seen.update(by_path)
            for k in cap.FILES:
                self.assertIn(
                    original.f.ac.marker("peak-23"), by_path[cap.marker(k)].requires
                )
                self.assertIn("--rebalance-teach", by_path[fit.marker(k)].command)
                self.assertIn(cap.marker(k), by_path[fit.marker(k)].requires)
                for panel in t.PANELS:
                    restore = by_path[trial.marker(k, fit.RESET, panel)]
                    self.assertIn(cap.prior.marker(k, panel), restore.requires)
                    for arm in (*fit.RULES, fit.PAD):
                        self.assertIn(trial.marker(k, arm, panel), restore.requires)
                        transfer = by_path[trial.marker(k, arm, t.TRANSFER)]
                        self.assertIn(trial.marker(k, arm, t.BOUND), transfer.requires)

    def test_comparing_rejects_mismatched_labels(self):
        cap, *_ = teach.stages(23)
        anchor = teach.parent.compact.f.ac
        old = {"tokens": [1], "records": [[0, 0, 0, 1, 6]]}
        new = {"tokens": [1], "records": [[0, 0, 0, 1, 7]]}
        with (
            patch.object(cap, "checked", return_value=new),
            patch.object(anchor, "checked", return_value=old),
        ):
            self.assertIs(teach.compare(23, "guided-23"), new)
            new["records"][0][3] = 2
            with self.assertRaisesRegex(ValueError, "labels"):
                teach.compare(23, "guided-23")

    def test_two_call_denominators(self):
        import dense_request_report as detail

        qs = [
            {"uid": i, "need": "both", "name": "n", "month": "m", "card": "a"}
            for i in range(96)
        ]
        records = [
            {
                "uid": i,
                "actions": [
                    ["facts", "n", 0],
                    ["web", "m", 0],
                    ["answer", "YES a 2.1", 0],
                ],
            }
            for i in range(96)
        ]
        records[0]["actions"].pop()
        records[1]["actions"][1][1] = "z"
        records[2]["actions"][0][1] = "o"
        records[3]["actions"][2][1] = "YES a 2.2"
        records[4]["actions"][1] = ["facts", "n", 0]
        records[5]["actions"] = records[5]["actions"][:1]
        data = {"first": {"rows": records[:48]}, "second": {"rows": records[48:]}}
        catalog = {"runs": {t.e.STATIC: {t.FIRST: {"data": data}}}}
        with (
            patch.object(t.e.g.t.task, "panel", return_value=qs[:48]),
            patch.object(t.e.g, "panel", return_value=qs[48:]),
            patch("width_study.read", return_value={"m": {"magnitude": 2.1}}),
            patch.object(detail.evidence, "target", return_value="YES"),
        ):
            self.assertEqual(metrics.chain(catalog), (95, 92, 1, 1, 1, 91, 91, 90, 90))


class ScaleTests(unittest.TestCase):
    def test_preference_sign_and_cross_budget_prediction(self):
        import dense_rebalance_scale as scale

        p = scale.plan

        def observation(r, t):
            return [(0, r)] * 24 + [(0, t)] * 24

        obs = [observation(0, 0)]
        for mask in p.draw(23):
            for sign in (1, -1):
                obs.append(observation(2 - sign * mask[0], 2 + sign * mask[0]))
        truth = scale.differences(obs)
        self.assertEqual(truth["reasoning"], [m[0] for m in p.draw(23)])
        guess = scale.forecast(obs)
        self.assertEqual(guess["combined"], [0] * 32)
        self.assertEqual(guess["tools"], [-v for v in guess["reasoning"]])
        self.assertGreater(
            sum(
                v * m[0] > 0
                for v, m in zip(guess["reasoning"], p.draw(16), strict=True)
            ),
            16,
        )
        with (
            patch.object(p, "draw", return_value=[[-v for v in m] for m in p.draw(16)]),
            self.assertRaisesRegex(ValueError, "opposite"),
        ):
            scale.forecast(obs)
