import unittest
from itertools import pairwise

import numpy as np

import dense_three_topic_report as r

trial, fit, data = r.trial, r.fit, r.data


class TopicTest(unittest.TestCase):
    def test_unchanged_evidence(self):
        q = {
            "domain": 0,
            "above": True,
            "system": "USGS exhibit largest global earthquake magnitude",
            "user": "Exhibit Isle. Is the largest global earthquake magnitude in its sample month at least 6.4?\nIsle exhibit. Sample month 2002-10. Catalog card 626.\nUSGS 2002-10. Maximum magnitude 7.5.\nLookups remaining: 2. Next action?",
            "gold": "YES 626 7.5",
        }
        for key in (*data.TRAIN, data.WIND):
            changed = data.recast(q, key, "Isle")
            self.assertEqual(changed["gold"], q["gold"])
            for value in ("7.5", "2002-10", "Isle", "626", "at least 6.4"):
                self.assertEqual(changed["user"].count(value), q["user"].count(value))
            self.assertNotIn("USGS", changed["system"] + changed["user"])
            self.assertNotIn("earthquake", changed["system"] + changed["user"])
        self.assertRaises(ValueError, data.recast, q, data.WIND, "NoSuchSubject")

    def test_intervention_equivalent_to_activated_correction(self):
        rng = np.random.default_rng(4527)
        old = rng.normal(size=(4, 7))
        x = rng.normal(size=(19, 7))
        shifted = x[:8] + rng.normal(size=(1, 7))
        gram = x.T @ x + fit.RIDGE * np.eye(7)
        d = shifted - x[:8]
        new = fit.solve(gram, d, old)
        design = np.vstack([x, d, np.sqrt(fit.RIDGE) * np.eye(7)])
        goal = np.vstack([np.zeros((len(x), 4)), -d @ old.T, np.zeros((7, 4))])
        coef = np.linalg.lstsq(design, goal, rcond=None)[0]
        np.testing.assert_allclose(
            shifted @ new.T, shifted @ old.T + shifted @ coef, atol=1e-6
        )
        self.assertLess(np.linalg.norm(d @ new.T), np.linalg.norm(d @ old.T))
        np.testing.assert_allclose(
            fit.solve(gram, np.zeros_like(d), old), old, rtol=1e-6
        )

    def test_negative_and_mean_controls(self):
        x = np.arange(24.0).reshape(8, 3)
        wrong = np.roll(np.arange(8), 1)
        variants = [x + 1, x - 2]
        a, b, c = (fit.differences(x, variants, k, wrong) for k in fit.EDITS)
        np.testing.assert_allclose(a.T @ a, b.T @ b)
        self.assertFalse(np.allclose(a, c))
        self.assertEqual(b.shape, (2, 3))
        self.assertRaises(ValueError, fit.differences, x, variants, fit.BASE, wrong)

    def test_no_unseen_readout_training(self):
        self.assertRaises(ValueError, fit.trace.inputs, data.WIND)
        self.assertRaises(ValueError, fit.trace.stage, data.WIND)
        self.assertEqual(fit.path(fit.RESET), fit.parent.path(fit.parent.BOTH))
        self.assertEqual(trial.marker(fit.BASE), trial.old.marker(fit.parent.BOTH))
        self.assertNotEqual(trial.marker(fit.BASE, trial.WIND), trial.marker(fit.BASE))
        self.assertEqual(trial.sessions().b.PAD, fit.BASE)
        self.assertEqual(trial.sessions().b.RESET, fit.RESET)
        self.assertIsNot(trial.sessions().s, trial.original_tools.stage().s)
        for panel in (*trial.ORDERS, "sessions"):
            jobs = list(trial.jobs(panel))
            self.assertIn(fit.READY, jobs[0].requires)
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
        self.assertEqual(r.teacher.reference().N, 480)
        self.assertNotEqual(r.teacher.reference().DEST, r.teacher.source.DEST)

    def test_counts_cluster_by_subject(self):
        self.assertEqual(
            r.changes(
                {0, 1, 2, 3, 40, 81}, {0, 1, 3, 40, 41, 80, 81}, {0, 40, 41, 80}, 120
            ),
            [5, 2, 3, 2, 1, 1],
        )
        self.assertRaises(ValueError, r.changes, {42}, {1}, set(), 40)

    def test_final_fields_count_only_parsed_answers(self):
        from types import SimpleNamespace

        tasks = [{"month": "M", "card": "165"}] * 5
        turns = [
            [["answer", "YES 165 5.2", 6]],
            [["answer", "NO 165 5.2", 6]],
            [["answer", "YES 166 5.2", 6]],
            [["answer", "YES 165 5.1", 6]],
            [["cutoff", "", 24]],
        ]
        self.assertEqual(
            r.answer_fields(
                tasks,
                turns,
                {"M": {"magnitude": 5.2}},
                SimpleNamespace(target=lambda q, catalog: "YES"),
            ),
            [5, 4, 3, 3, 3, 2, 1],
        )

    def test_extra_call_cannot_recover_first_failure(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch

        q = {
            "name": "A",
            "condition": "C",
            "above": True,
            "need": "one",
            "card": "165",
            "month": "M",
        }
        e = NS(
            NEEDS={"one": ["web"]},
            keys=lambda q: {"web": "M"},
            target=lambda q, c: "YES",
        )
        service = NS(
            PANELS=[("a", NS(panel=lambda: [q])), ("b", NS(panel=list))],
            g=NS(e=e, h=NS(x=NS(h=NS(SNAPSHOT=None)))),
        )
        actions = [["web", "M", 4], ["web", "M", 4], ["answer", "YES 165 5.2", 6]]
        doc = {"a": {"rows": [{"actions": actions}]}, "b": {"rows": []}}
        with patch.object(r, "read", return_value={"M": {"magnitude": 5.2}}):
            self.assertEqual(
                r.terminal(
                    doc, {("Search A", ("A", "C", True)): "extra"}, service, set()
                ),
                [1, 0, 0, 0, 0, 0, 0],
            )
