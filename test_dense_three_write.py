import unittest

import dense_three_report as report

t = report.t
w = t.w


class FourChannelWrite(unittest.TestCase):
    def test_layout_preserves_inherited_scales(self):
        import numpy as np

        old = {}
        for k in [w.pair.GATE, w.pair.UP]:
            old[k + w.A] = np.ones((2, w.W), dtype="<f2")
            old[k + w.B] = np.zeros((8448, 2), dtype="<f2")
        old[w.D + w.A] = np.ones((4, w.H), dtype="<f2")
        old[w.D + w.B] = np.ones((w.W, 4), dtype="<f2")
        old[w.pair.DOWN + w.A] = np.zeros((8, 8448), dtype="<f2")
        old[w.pair.DOWN + w.B] = np.zeros((w.W, 8), dtype="<f2")
        old[w.pair.DOWN + w.B][:, :4] = 1.0
        out = w.padded(old)
        self.assertEqual(out[w.D + w.B].shape, (w.W, 8))
        self.assertTrue((out[w.D + w.B][:, :4] == 2).all())
        self.assertTrue((out[w.pair.DOWN + w.B] == 0.5).all())
        old[w.pair.GATE + w.B][2, 1] = 1
        with self.assertRaises(ValueError):
            w.padded(old)

    def test_calculation_with_physical_output_sign(self):
        import numpy as np

        rng = np.random.default_rng(994)
        x = rng.normal(size=(28, 10))
        wts = rng.normal(size=(10, 7))
        signs = w.m.scores(x @ wts)
        for method in [w.THREE, w.TWO, w.RECODE]:
            gates, up, d = w.factors(method, wts)
            y = w.activate(x, gates, np.tile(up, (4, 1))) @ d
            np.testing.assert_array_equal(np.sign(y), np.sign(signs[method]))
            if method == w.TWO:
                np.testing.assert_allclose(y, signs[method], atol=1.0e-9)

    def test_write_cancels_the_original_columns(self):
        import numpy as np

        idx = np.array([1, 3, 6, 9])
        x = np.eye(4)
        g = np.zeros((4, 4))
        up = x.copy()
        down = x.copy()
        layout = {}
        for k in (w.G, w.U):
            layout[k + w.A] = np.zeros((4, 4), dtype="<f2")
            layout[k + w.B] = np.zeros((10, 4), dtype="<f2")
        layout[w.D + w.A] = np.zeros((8, 10), dtype="<f2")
        layout[w.D + w.B] = np.zeros((4, 8), dtype="<f2")
        wts = np.ones((4, 7))

        def write(name):
            d = w.install(name, layout, idx, (g, up, down), np.ones(4), wts, np.ones(4))
            return down + 0.25 * d[w.D + w.B][:, 4:] @ d[w.D + w.A][4:, idx]

        np.testing.assert_array_equal(write(w.PAD), down)
        np.testing.assert_array_equal(write(w.MUTE), 0.0)
        np.testing.assert_array_equal(write(w.THREE), -write(w.REVERSE))

    def test_job_chain(self):
        for mode in t.MODES:
            jobs = list(t.jobs(mode))
            self.assertEqual(jobs[-1].marker, t.marker(mode, w.RESET))
            self.assertEqual(len(jobs), 8)
            for i, job in enumerate(jobs):
                self.assertEqual(job.command[1], ".local/gpu.lock")
                if i:
                    self.assertIn(jobs[i - 1].marker, job.requires)
                if mode != t.DIRECT:
                    self.assertIn(t.marker(t.DIRECT, w.RESET), job.requires)
