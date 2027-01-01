import unittest
from itertools import pairwise

import numpy as np

import dense_three_offset_teacher as teacher

trial = teacher.trial
fit, data = trial.fit, trial.data


class OffsetFitTests(unittest.TestCase):
    def test_no_assigned_answers(self):
        qs = data.questions(data.TRAIN)
        other, folds = fit.pairs(qs)
        reversed_answers = [q._replace(answer="unused") for q in qs]
        both = fit.pairs(reversed_answers)
        for a, b in zip((other, folds), both, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(len(qs), 1152)
        self.assertEqual(len(set(folds)), 8)
        for i, j in enumerate(other):
            self.assertEqual(folds[i], folds[j])
            self.assertNotEqual(qs[i].side, qs[j].side)
            self.assertEqual(qs[i].code, qs[j].code)
        reserved = data.questions(data.REPEAT)

        def entities(items):
            return {m[0] for q in items for m in data.ENTITY.finditer(q.prompt)}

        self.assertFalse(entities(qs) & entities(reserved))
        self.assertFalse(
            set(data.PREFIX[data.TRAIN] + data.PREFIX[data.REPEAT]) & set(data.BASE)
        )
        self.assertEqual(len(trial.logic.profile.indices(reserved)), 288)

    def test_learn_shared_component(self):
        pairs = np.arange(64) ^ 1
        folds = (np.arange(64) // 2) % 8
        obs = np.stack([np.ones(64), np.tile([-1.0, 1.0], 32)], axis=1)
        up = 4 + obs[:, 1]
        slope = np.ones(64)
        delta, scores, pick = fit.solve(obs, up, slope, up, pairs, folds)
        self.assertEqual(scores[0][0], 0)
        self.assertEqual(scores[pick][0], 32)
        np.testing.assert_allclose(up + obs @ delta, obs[:, 1], atol=0.002)
        self.assertRaises(
            ValueError, fit.solve, obs, up, slope, up, pairs, np.arange(64)
        )
        self.assertRaises(
            ValueError, fit.solve, obs, up, slope, up, np.arange(64), folds
        )

    def test_rollbacks_and_reference(self):
        for panel in (trial.KNOWN, trial.NEW, trial.TOOLS):
            tasks = list(trial.jobs(panel))
            self.assertEqual(len(tasks), 4)
            self.assertIn(fit.READY, tasks[0].requires)
            for a, b in pairwise(tasks):
                self.assertIn(a.marker, b.requires)
            self.assertIn(trial.SCRIPT.name, tasks[0].command)
        self.assertIn(trial.marker(trial.NEW, fit.RESET), teacher.job().requires)
        self.assertEqual(teacher.reference().LIMIT, 24)
        self.assertEqual(teacher.reference().DEST, teacher.DEST)
        self.assertEqual(teacher.reference().N, 1152)
        self.assertEqual(trial.sessions().ORDER, fit.ORDER)
        self.assertIsNot(trial.sessions().s, trial.earlier.stage().s)
        self.assertIn("ffn_up-13", fit.trace.program())
