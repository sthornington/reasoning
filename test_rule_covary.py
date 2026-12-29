import unittest

import numpy as np

import rule_covary as c


class TokenProjectionTests(unittest.TestCase):
    def test_both_regression_shapes(self):
        rng = np.random.default_rng(381)
        for rows, width in ((27, 5), (5, 27), (27, 27)):
            x = rng.normal(size=(rows, width))
            y = rng.normal(size=(rows, 12))
            labels = [y[:3], y[3:]]
            direct, bias = c.ridge(x, y)
            streamed = c.values([x[:3], x[3:]], labels)
            np.testing.assert_allclose(direct, streamed, atol=1e-10, rtol=1e-9)
            np.testing.assert_allclose(
                (x @ direct + bias).mean(0), y.mean(0), atol=1e-9
            )
        with self.assertRaises(ValueError):
            c.values([x[:3]], labels)

    def test_attention_is_first_order_covariance(self):
        rng = np.random.default_rng(5734)
        x = rng.normal(size=(16, 8))
        k = rng.normal(size=8)
        v = rng.normal(size=(8, 12))
        actual = c.moments(x, v) @ k
        scale = 100000.0
        approximate = c.heads(x @ k / scale, x @ v) * len(x) * scale / 2
        np.testing.assert_allclose(actual, approximate, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(c.heads(x @ k, x @ v), -c.heads(-x @ k, x @ v))
        np.testing.assert_allclose(c.heads(x @ k + 1, x @ v + 3), c.heads(x @ k, x @ v))

    def test_teacher_inputs_only_in_fit(self):
        self.assertNotIn(c.TEST, c.r.TRAIN)
        for name in c.cap.PANELS:
            self.assertIn(c.cap.marker(name), c.job().requires)
            self.assertEqual(c.cap.job(name).command[:2], ("flock", ".local/gpu.lock"))
        with self.assertRaises(ValueError):
            c.cap.marker("Sixth")
        with self.assertRaises(ValueError):
            c.path(2)

    def test_joint_extremes_and_ties(self):
        y = np.tile([1.0, -1.0, 0.0], (4, 1))
        actual = y.copy()
        actual[0, 2] = 1
        actual[1, 2] = -1
        self.assertEqual(c.successes(actual, y), ([3, 3, 2], {1}))
        self.assertEqual(c.successes(np.zeros_like(y), y), ([0, 0, 0], set()))

    def test_token_targets_include_last_piece(self):
        names = c.NAMES[:4]
        pieces = [frag for name in names for frag in (name[:1], name[1:], " ")] * 3
        y = c.mentions(["prefix ", *pieces], "".join(pieces))
        self.assertEqual(y.shape, (37, 12))
        self.assertEqual(y[2::3].sum(), 12)
        np.testing.assert_array_equal(y.sum(0)[:4], [3] * 4)
        with self.assertRaises(ValueError):
            c.mentions(["unrelated"], "".join(pieces))


class TransferTests(unittest.TestCase):
    def test_signal_shape_and_finiteness(self):
        from io import BytesIO

        import rule_covary_trial as trial

        def encode(x):
            f = BytesIO()
            np.save(f, x, allow_pickle=False)
            return f.getvalue()

        data = np.arange(144 * 12, dtype=np.float64).reshape(144, 12)
        np.testing.assert_equal(np.array(trial.matrix(encode(data))), data)
        for x in (
            data[:143],
            data.T,
            data.astype(np.float32),
            np.full_like(data, np.nan),
        ):
            with self.assertRaises(ValueError):
                trial.matrix(encode(x))

    def test_arms_and_rollback(self):
        import rule_covary_trial as trial

        src = trial.sources()[2]
        for name in trial.ARMS[2:]:
            self.assertEqual(src.count(f'inject("{name}",'), 1)
        self.assertIn("Rollback altered replies", src)
        self.assertIn("Self swap changed answers", src)
        self.assertIn(c.DONE, trial.job().requires)
        self.assertEqual(trial.job().command[:2], ("flock", ".local/gpu.lock"))
