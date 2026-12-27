"""Validate the corrective columns independently of the source weights."""

import unittest
from unittest.mock import patch

import bit_cpu as cpu
import ffn_residual as r
import live_reserve as live
import logic_deploy
import logic_fit
import residual_deploy as d
import residual_probe as probe
import residual_report as report

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "Run in the offline NumPy container")
class ResidualNumerics(unittest.TestCase):
    def test_gain_includes_correlations(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(128, 11)).astype("f4")
        x[:, 5] = x[:, 6] * 2
        gram = x.T @ x / len(x)
        ids = np.array([2, 4, 1, 6, 5, 8, 7])
        chosen = np.array([0, 1, 3])
        error = rng.normal(size=(9, len(ids))).astype("f4")
        normal, cross, fit = r.correction(error, gram, ids, chosen)
        for candidate in (fit, error[:, chosen], np.zeros_like(fit)):
            baseline = x[:, ids] @ error.T
            after = baseline - x[:, ids[chosen]] @ candidate.T
            observed = np.mean(baseline**2 - after**2)
            self.assertAlmostEqual(
                r.predicted_gain(candidate, normal, cross), observed, places=5
            )
        self.assertGreater(
            r.predicted_gain(fit, normal, cross),
            r.predicted_gain(error[:, chosen], normal, cross),
        )

    @unittest.skipUnless(r.o.LIB.exists(), "Requires pinned local GGUF library")
    def test_real_q3_suffix_preserves_old_columns(self):
        g = r.o.tensors.library()
        rng = np.random.default_rng(7213)
        x = rng.normal(0, 0.2, (37, 256)).astype("f4")
        x[:, -96:] = 0
        x[0] = 0
        before = r.pack(x)
        old = before.copy()
        target = rng.normal(0, 0.06, (37, 96)).astype("f4")
        w = rng.random(96).astype("f4")
        new, realized = r.suffix(g, before, target, w)
        np.testing.assert_array_equal(before, old)
        actual = g.dequantize(new, g.GGMLQuantizationType.Q3_K)
        base = g.dequantize(old, g.GGMLQuantizationType.Q3_K)
        np.testing.assert_array_equal(actual[:, :160], base[:, :160])
        np.testing.assert_array_equal(actual[:, 160:], realized)
        np.testing.assert_array_equal(actual[0], 0)
        self.assertLess(
            np.sum((realized - target) ** 2 * w), np.sum(target**2 * w) * 0.12
        )
        with self.assertRaises(ValueError):
            r.suffix(g, before, target[:, :-1], w)


class TrialControls(unittest.TestCase):
    def test_depth_retention(self):
        a, b = (
            [{"uid": i, "right": i in wins} for i in range(180)]
            for wins in ({0, 1, 2, 3, 6, 8}, {0, 1, 2, 4, 6, 7, 8})
        )
        self.assertEqual(
            report.depth_retention(a, b), [(3, 0, 0), (0, 1, 1), (2, 0, 1), (1, 0, 1)]
        )
        with self.assertRaises(ValueError):
            report.depth_retention(a, b[::-1])

    def test_fresh_pairs(self):
        cases = [q for seed in probe.SEEDS for q in probe.cases(seed)]
        self.assertEqual(len({q.prompt for q in cases}), 64)
        self.assertFalse({q.prompt for q in cases} & {q.prompt for q in live.fresh()})
        for left, right in zip(cases[::2], cases[1::2], strict=True):
            self.assertNotEqual(left.answer, right.answer)
            self.assertEqual(left.domain, right.domain)

    def test_files_and_dependencies(self):
        self.assertEqual(set(cpu.CORRECTIONS), {"repair-parent", *d.ROLES})
        self.assertEqual(live.REPAIR, d.ROLES)
        jobs = list(d.jobs())
        self.assertEqual(len({j.key for j in jobs}), 9)
        self.assertEqual(len({j.marker for j in jobs}), 9)
        for key, arm in d.ROLES.items():
            self.assertEqual(live.portable_format(key), r.fmt(arm))
            self.assertEqual(cpu.model(key), r.path(arm))
            task = next(j for j in jobs if j.key == "live-" + key + "-reserve")
            self.assertIn(live.path("core", "reserve"), task.requires)
            self.assertIn(live.path("teacher", "ordinary"), task.requires)
            self.assertIn(d.trace.tool.done(key), task.requires)
            self.assertIn(r.DONE, task.requires)

    def test_same_calibration(self):
        record = {
            "selection": [1, 4],
            "before": 1,
            "calibration": "x",
            "covered": 0.3,
            "gain": 0,
        }
        fake = {k: {"layers": [dict(record)]} for k in r.ARMS}
        self.assertEqual(len(report.corrections(fake)), len(r.ARMS))
        fake["fit"]["layers"][0]["selection"] = [8, 10]
        with self.assertRaises(ValueError):
            report.corrections(fake)

    def test_coalesce_only_identical_labels(self):
        with (
            patch.object(logic_fit.t, "DONE") as marker,
            patch.object(logic_fit, "training") as train,
        ):
            marker.is_file.return_value = False
            self.assertFalse(logic_fit.duplicate_control())
            marker.is_file.return_value = True
            train.side_effect = lambda key: [[key]]
            self.assertFalse(logic_fit.duplicate_control())
            self.assertEqual(
                len(list(logic_deploy.jobs())),
                len(list(logic_deploy.jobs(coalesce=True))),
            )
            train.side_effect = lambda key: [["same"]]
            self.assertTrue(logic_fit.duplicate_control())
            active = {j.key for j in logic_deploy.jobs(coalesce=True)}
            self.assertIn("logic-small-paired-direct", active)
            self.assertNotIn("logic-small-key-direct", active)
