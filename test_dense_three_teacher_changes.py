import unittest
from unittest.mock import patch

import numpy as np

import dense_three_teacher_changes_report as report

stage, earlier = report.stage, report.earlier


class ChangeTests(unittest.TestCase):
    def test_pass_and_fallback(self):
        measured = earlier.stages(({0, 1, 2, 3}, {1, 2}), {0, 2, 4}, {2, 4})
        self.assertEqual(measured, (4, 2, 1, 2, 1, 1, 3, 2))
        with self.assertRaises(ValueError):
            earlier.stages(({0}, {1}), set(), set())
        with self.assertRaises(ValueError):
            earlier.stages(({0}, {0}), set(), {0})

    def test_pair_offsets_and_sign(self):
        logp = np.random.default_rng(9033).normal(size=(16, 4))
        targets = stage.targets(logp)

        def centered(y):
            groups = y.reshape(2, 8, 3)
            return groups - groups.mean(axis=1, keepdims=True)

        source = centered(stage.old.targets(logp)[stage.old.SOFT])
        np.testing.assert_allclose(centered(targets[stage.CENTER]), source)
        for name in stage.EDITS:
            blocks = targets[name].reshape(2, 8, 3)
            np.testing.assert_allclose(blocks.mean(axis=1), [[0.5, 0.25, 0.25]] * 2)
            np.testing.assert_allclose(blocks.sum(axis=2), 1.0)
        scaled = centered(targets[stage.SCALE])
        np.testing.assert_allclose((scaled**2).sum(axis=(1, 2)), 5)
        np.testing.assert_allclose(centered(targets[stage.REVERSE]), -scaled)
        self.assertTrue(np.all(scaled * source > 0))
        np.testing.assert_allclose(
            stage.targets(logp[:8])[stage.SCALE], targets[stage.SCALE][:8]
        )
        with self.assertRaises(ValueError):
            stage.targets(np.zeros((8, 4)))
        with self.assertRaises(ValueError):
            stage.targets(logp[:-1])

    def test_teacher_margin_and_greedy_disagree(self):
        items = []
        for k in [0, 0, 0, 0, 1, 1, 2, 2]:
            scores = np.array([-1.0, -5.0, -5.0, -6.0])
            scores[k] += 0.5
            items.append((None, earlier.coach.TOKENS[0], *scores))
        self.assertEqual(
            [r[2:] for r in earlier.teacher_shifts(items)], [(2, 2, 0)] * 3
        )
        with self.assertRaises(ValueError):
            earlier.teacher_shifts(items[:-1])
        items = [
            (None, earlier.coach.TOKENS[k], *v[2:])
            for k, v in zip([0, 0, 0, 0, 1, 1, 2, 3], items, strict=True)
        ]
        self.assertEqual(
            [r[2:] for r in earlier.teacher_shifts(items)], [(2, 2, 2)] * 3
        )

    def test_observation_location_crosses_by_topic(self):
        with patch.object(earlier.first.fit, "held_roles", return_value=[0] * 384):
            rows = earlier.teacher_orders(
                [0, 1], [(None, {0, 192, 193}), (None, {0, 1, 193, 194})]
            )
            self.assertIn("| Catalog | 384 | 4 | 3 | 2 | 1 | 2 |", rows)

    def test_common_start(self):
        first = {a: list(range(20)) for a in stage.old.ORDER[:-1]}
        second = {a: list(range(20)) for a in stage.ORDER[:-1]}
        rows = list(report.combined(first, second))
        self.assertEqual(len(rows), 7)
        self.assertIn("| scaled | 0 | 1 | 2 | 5 | 9 | 10 | 11 | 15 | 16 | 17 |", rows)
        second[stage.BASE][0] += 1
        with self.assertRaises(ValueError):
            list(report.combined(first, second))

    def test_isolated_markers_and_driver(self):
        self.assertFalse(set(earlier.milestones()) & set(report.milestones()))
        self.assertEqual(stage.fit.sessions.engine.ORDER, stage.ORDER)
        self.assertEqual(stage.fit.model.EDITS, stage.EDITS)
        self.assertEqual(stage.old.study.model.EDITS, stage.old.EDITS)
        for c in stage.fit.f.cap.CUTS:
            tasks = list(stage.jobs(c))
            self.assertIn(stage.old.marker(c), tasks[0].requires)
            self.assertIn("--teacher-change-fit", tasks[0].command)
            self.assertTrue(all(stage.SCRIPT.name in j.command for j in tasks[1:]))
            self.assertTrue(all(j.key.startswith("teacher-change-") for j in tasks))
            self.assertTrue(all(j.marker.is_relative_to(stage.ROOT) for j in tasks))
            self.assertEqual(len(tasks), 14)
            self.assertEqual(stage.s.head(c, stage.BASE), stage.old.head(c, stage.BASE))
