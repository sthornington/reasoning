"""Check symmetry, failure cases and alignment of the export comparisons."""

import unittest

import bit_deploy as d
import ffn_order as o
import ffn_order_report as summary
import live_reserve as live

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "Run the offline NumPy test environment")
class ChannelOrder(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(132)
        self.old = tuple(
            rng.normal(0, 0.2, shape).astype("f4")
            for shape in [(512, 32), (512, 32), (32, 512)]
        )
        self.imp = rng.permutation(512).astype("f4")
        self.orders = o.orders(self.imp, self.old[-1], o.SEED)
        self.probe = rng.normal(size=(32, 2))

    def test_linked_axes(self):
        self.assertEqual(self.orders.keys(), o.ARMS.keys())
        repeated = o.orders(self.imp, self.old[-1], o.SEED)
        for name, ids in self.orders.items():
            np.testing.assert_array_equal(ids, repeated[name])
            new = o.linked(*self.old, ids)
            self.assertLess(o.check_function(self.old, new, self.probe), 1e-10)
        wrong = o.linked(*self.old, self.orders["energy"])
        with self.assertRaises(ValueError):
            o.check_function(self.old, (*wrong[:2], self.old[2]), self.probe)
        with self.assertRaises(ValueError):
            o.linked(*self.old, np.zeros(512, dtype=int))

    def test_energy_groups_and_intact_blocks(self):
        np.testing.assert_array_equal(
            self.imp[self.orders["energy"]], np.arange(511, -1, -1)
        )
        bins = (self.imp[self.orders["spread"]] // 32).reshape(-1, 16)
        np.testing.assert_array_equal(np.sort(bins), np.tile(np.arange(16), (32, 1)))
        np.testing.assert_array_equal(
            self.orders["blocks"].reshape(-1, 256) % 256,
            np.tile(np.arange(256), (2, 1)),
        )

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            o.orders(-self.imp, self.old[-1], o.SEED)
        with self.assertRaises(ValueError):
            o.orders(self.imp[:-1], self.old[-1][:, :-1], o.SEED)


class OrderReport(unittest.TestCase):
    def test_layer_weighting(self):
        err, plain, weighted, lower = summary.effects(
            [
                {"prior": [1, 2], "after": [1.5, 1], "relative": 1e-15},
                {"prior": [100, 1], "after": [50, 1 + 1e-15], "relative": 2e-15},
            ]
        )
        self.assertEqual(err, 2e-15)
        self.assertEqual(summary.percent(plain), "0.00%")
        self.assertEqual(summary.percent(weighted), "-25.00%")
        self.assertEqual(lower, 1)

    def test_export_dependencies(self):
        jobs = {j.key: j.requires for j in (*d.jobs(), *live.precision_jobs())}
        for role, arm in d.SORTED.items():
            self.assertEqual(live.portable_format(role), d.fmt(role))
            marker = o.path(arm).with_suffix(".json")
            self.assertIn(marker, jobs["precision-direct-" + role])
            for mode in live.MODES:
                prereqs = jobs[f"live-{role}-{mode}"]
                self.assertIn(marker, prereqs)
                self.assertIn(d.tool.done(d.key(role)), prereqs)
            self.assertIn(live.path(role, "ordinary"), jobs[f"live-{role}-reserve"])
