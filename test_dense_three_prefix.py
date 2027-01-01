import unittest
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import dense_three_prefix_lock as replay

trial, fit = replay.trial, replay.fit
capture = fit.capture


class PrefixChecks(unittest.TestCase):
    def test_training_suffix_extraction(self):
        n = capture.SIZE
        traces = [b"x" + tag * n for tag in (b"a", b"b", b"a")]
        stage = SimpleNamespace(
            LAYERS=(12,),
            b=SimpleNamespace(STATS=SimpleNamespace(size=2)),
            spans=lambda seq: [(i * (n + 1), n + 1) for i in range(len(seq))],
        )
        with TemporaryDirectory() as td:
            path = Path(td) / "states.bin"
            path.write_bytes(b"".join(traces) + b"00")
            self.assertEqual(
                capture.extract(path, [1, 2], [0], stage), b"a" * n + b"b" * n
            )
            self.assertRaises(ValueError, capture.extract, path, [1, 2], [1], stage)
            path.write_bytes(path.read_bytes()[:-1])
            self.assertRaises(ValueError, capture.extract, path, [1, 2], [0], stage)

    def test_metric_matches_full_weighted_regression(self):
        rng = np.random.default_rng(1045)
        x, z = rng.normal(size=(70, 9)), rng.normal(size=(19, 9))
        old, target = rng.normal(size=9), rng.normal(size=70)
        g = x.T @ x + 0.01 * np.eye(9)
        start = np.linalg.solve(g, x.T @ target + 0.01 * old)
        ref = np.linalg.lstsq(
            np.vstack([x, 0.1 * np.eye(9), 8 * z]),
            np.r_[target, 0.1 * old, 8 * z @ old],
            rcond=None,
        )[0]
        actual = fit.conserve(g, start, old, z)
        np.testing.assert_allclose(actual, ref, atol=1e-6)
        self.assertLess(
            np.linalg.norm(z @ (actual - old)), np.linalg.norm(z @ (start - old))
        )
        np.testing.assert_allclose(fit.conserve(g, old, old, z), old, atol=1e-6)
        self.assertRaises(ValueError, fit.conserve, g, start, old, z[:, 1:])
        self.assertRaises(ValueError, fit.conserve, g, start, old, z, -1)

    def test_movement_ties_and_misses(self):
        # All three start right. A tie stays on the earlier token.
        scores = np.eye(3).ravel()
        anchors = np.zeros((3, 4))
        anchors[0, 3] = 1.1
        anchors[2, 2] = 1
        offsets = np.arange(4) * 3
        indices = np.arange(9).reshape(3, 3)
        self.assertEqual(fit.measure(scores, anchors, offsets, indices), [3, 1, 1, 1])
        scores[1] = 1.05
        self.assertEqual(fit.measure(scores, anchors, offsets, indices), [2, 0, 1, 0])
        self.assertRaises(
            ValueError, fit.measure, scores, anchors[:, :3], offsets, indices
        )

    def test_independent_deployment(self):
        z = trial.stage()
        self.assertEqual(z.sessions().ORDER, fit.ORDER)
        self.assertIsNot(z.sessions().s, trial.previous.sessions().s)
        self.assertEqual(fit.path(fit.RESET), fit.key.path(fit.BASE))
        self.assertEqual(capture.SIZE, 4 * 2816 * 2)
        for panel in [trial.DIRECT, trial.TOOLS]:
            jobs = list(trial.jobs(panel))
            self.assertIn(fit.READY, jobs[0].requires)
            self.assertEqual(len(jobs), 5)
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
            self.assertIn("dense_three_prefix_trial.py", jobs[0].command)
        self.assertIs(replay.study().build_stage(), replay.lock.build_stage())
        self.assertIs(replay.study().key, z)
        for job in replay.jobs():
            self.assertIn(z.sessions().marker(fit.RESET), job.requires)

    def test_catalog_alias_only(self):
        import dense_three_wind_alias_report as wind

        rows = [
            ("FACT Example airport", True),
            ("FACT Example airport", False),
            ("FACT Other airport", True),
            ("FACT Example", True),
            ("FACT Example  airport", True),
            ("FACT Example Airport", True),
        ]
        qs = [{"gold": "FACT Example"}] * len(rows)
        self.assertEqual(wind.score(rows, qs), ({3}, {0, 3}))
        for text in (
            "FACT Two names airport",
            "WEB Example airport",
            "FACT Example airport.",
            "FACT Example airport airport",
        ):
            self.assertEqual(wind.catalog(text), text)
