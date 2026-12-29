import unittest

import numpy as np

import rule_time_gate as f
import rule_time_gate_trial as trial
import rule_time_replay as replay


class TimeGateTests(unittest.TestCase):
    def test_paired_labels_and_preservation(self):
        old = np.array([1.0, -1.0, 2.0, -2.0])
        late = np.array([0.6, -0.2, 0.5, -0.25])
        a, b = [v[:, None] * np.repeat([1, -1], 12) for v in (old, late)]
        x0, x1 = np.eye(8).reshape(2, 4, 8)
        y = f.targets(a, b)
        np.testing.assert_allclose(y[:, 0], old - late)
        np.testing.assert_allclose(y[:, 1], -old - late)
        d = f.solve(x0, a, x1, b)
        np.testing.assert_allclose(x1 @ d, y / (1 + f.RIDGE))
        np.testing.assert_allclose(x0 @ d, 0)
        self.assertLess(f.errors((x0, a, x1, b), d[:, 0])[0], 0.01)
        with self.assertRaises(ValueError):
            f.targets(a[:3], b[:3])
        with self.assertRaises(ValueError):
            f.solve(x0 * 0, a, x1 * 0, b)

    def test_frozen_layout(self):
        rng = np.random.default_rng(77)
        blocks = rng.integers(256, size=(24, 2, 144), dtype=np.uint8)
        original = f.codes(blocks)
        self.assertEqual(original.shape, (24, 512))
        np.testing.assert_array_equal(f.replace(blocks, original), blocks)
        original[0, [0, 32, 256, 288]] = [8, 5, 3, 9]
        saved = f.replace(blocks, original)
        self.assertEqual(saved[0, :, 16].tolist(), [88, 147])
        np.testing.assert_array_equal(saved[:, :, :16], blocks[:, :, :16])
        np.testing.assert_array_equal(f.codes(saved), original)
        for invalid in (16, -1):
            original[1, 5] = invalid
            with self.assertRaises(ValueError):
                f.replace(blocks, original)

    def test_equal_reverse_feasible_at_extremes(self):
        q = np.full((24, 4), 7, dtype=np.int16)
        q[:, 0] = 0
        q[::2, 1] = 15
        unit = np.ones_like(q, dtype=float)
        unit[0, 2] = 0
        delta = np.array([10, -0.5, 1 / 24, 0.5 / 24])
        moves = f.steps(q, unit, delta)
        np.testing.assert_allclose(f.signed((moves * unit).T), [0, -0.5, 1 / 24, 0])
        self.assertEqual(moves[0, 2], 0)
        self.assertTrue((np.abs(moves) <= 1).all())
        for changed in (q + moves, q - moves):
            self.assertTrue((changed >= 0).all() and (changed <= 15).all())

    def test_separate_fit_and_replay(self):
        fifth = f.r.marker("Fifth")
        self.assertNotIn(fifth, f.job().requires)
        self.assertIn(fifth, replay.job().requires)
        for k in f.METHODS:
            self.assertIn(fifth, trial.job(k, "Fifth").requires)
            for task in trial.TASKS:
                job = trial.job(k, task)
                self.assertIn(f.DONE, job.requires)
                self.assertIn(trial.trial.marker("project", task), job.requires)
                self.assertEqual(job.command[-3:], ("rule_time_gate_trial.py", k, task))
        with self.assertRaises(ValueError):
            trial.job("matched", "Development")

    def test_preserve_teacher_wins_separately(self):
        from rule_time_gate_report import comparison

        self.assertEqual(
            comparison({1, 2, 3}, {2, 3, 4}, {1, 2, 5}), [3, 3, 1, 1, 3, 1, 2, 0, 1]
        )
        self.assertEqual(comparison({1, 2, 3}, {2, 3, 4})[4:], ["–"] * 5)

    def test_exchange_uses_gate_rows_from_alternate_file(self):
        import rule_time_exchange as ex
        import rule_time_exchange_report as rr

        short, long = ex.sources()
        self.assertIn('"blk.25.ffn_gate.weight"', short)
        self.assertNotIn('"blk.25.ffn_up.weight"', short)
        self.assertNotIn("2*ggml_fp16_to_fp32", short)
        self.assertIn("load_gate(gain,argv[2]);", long)
        self.assertEqual(rr.order("matched", "10"), ("matched", "project", "matched"))
        self.assertEqual(rr.order("project", "01"), ("project", "project", "matched"))
        self.assertEqual(
            len({rr.order(k, m) for k in ex.FILES for m in ex.d.t.MODES}), 8
        )
        for k in ex.FILES:
            self.assertIn(trial.marker("matched", "Fifth"), ex.job(k).requires)

    def test_prospective_and_other_gains(self):
        from rule_time_exchange_report import overlap

        self.assertEqual(
            overlap({1, 2}, {2, 3, 4}, {2, 4, 5}, {1, 3, 4}),
            [3, 2, 1, 2, 1, 1, 1, 2, 1, 1],
        )

    def test_same_totals_can_hide_replaced_successes(self):
        from rule_time_exchange_report import attribution

        self.assertEqual(attribution({1, 2, 3}, {1, 4, 5}, {2, 4, 6}), [1, 1, 1, 1])
        self.assertEqual(attribution({1, 2, 3}, {1, 4, 5}, {1, 2, 3}), [0, 2, 2, 0])
