import struct
import unittest

import numpy as np

import dense_three_subject_report as report

m, f = report.m, report.f


class SubjectTests(unittest.TestCase):
    def test_observer(self):
        r = f.cap.runner
        for k in r.KINDS:
            program = r.make(k, False)
            self.assertIn("timing==14) ? pick(2) : selected", program)
            self.assertIn("timing==13 || timing==14 || timing==16", program)
            self.assertIn("if(j==q || j==q+1) continue;", program)
            self.assertNotIn("history[", r.BIND)
            self.assertNotIn("token", r.BIND)
        self.assertIn("u.resize(512", r.make(r.LOGIC, True))
        with self.assertRaises(ValueError):
            r.make(r.TOOLS, True)

    def test_masked_positions(self):
        u = np.zeros((512, 4))
        u[0, 0] = 0.8
        f.cap.validate(u.ravel(), 24, 1)
        for i, bad in ((1, 0.1), (2, -0.1), (8, np.nan), (8, 1.1), (35, -0.3)):
            v = u.copy()
            v[i, 0] = bad
            with self.assertRaises(ValueError):
                f.cap.validate(v.ravel(), 24, 1)

    def test_features_match_native_convolution(self):
        rng = np.random.default_rng(36672)
        x = rng.uniform(-1, 1, (6, 42, 4)).astype("<f4")
        w = rng.normal(size=(16, 4)).astype("<f4")
        lens = np.array([12, 15, 21, 34, 41, 42])
        scores = np.zeros((len(x), 42))
        for b in range(len(x)):
            for j in range(42):
                scores[b, j] = sum(
                    float(w[k, d]) * float(x[b, j - k - 1, d])
                    for k in range(min(j, 16))
                    for d in range(4)
                )
        np.testing.assert_allclose(f.windows(x) @ w.ravel(), scores, atol=1e-9)
        chosen = [scores[i, :n].argmax() for i, n in enumerate(lens)]
        np.testing.assert_array_equal(f.locate(x, lens, w.ravel()), chosen)

    def test_separate_targets(self):
        rng = np.random.default_rng(5993)
        x = rng.uniform(-0.1, 0.1, (32, 54, 4))
        idx = np.arange(len(x))
        lens = np.full(len(x), 46)
        a = rng.integers(3, 16, len(x))
        b = rng.integers(23, 37, len(x))
        x[idx, a, 0] = 1
        x[idx, a + 1, 1] = 1
        x[idx, b, 2] = -1
        y = np.stack([a + 7, b + 4], axis=1)
        rows = f.learn(x, lens, y)
        for k, c in ((f.JOINT, 0), (f.OTHER, 1), (f.LAG, 0)):
            np.testing.assert_array_equal(f.locate(x, lens, rows[k]), y[:, c])
        y[3, 0] = lens[3]
        with self.assertRaises(ValueError):
            f.learn(x, lens, y)

    def test_physical_installation(self):
        src = bytearray(935020)
        struct.pack_into("<i", src, f.POLICY, 10)
        src[f.START : f.END] = bytes([7]) * (f.END - f.START)
        rows = {k: struct.pack("<64f", *([i + 0.5] * 64)) for i, k in enumerate(f.MAPS)}
        out = f.install(bytes(src), rows)
        for k in (f.JOINT, f.SHIFT, f.LAG, f.OTHER):
            self.assertEqual(len(out[k]), 924012)
            self.assertEqual(out[k][f.START : -256], src[f.END :])
        for k in (f.READ, f.COPY):
            self.assertEqual(out[k][f.START : f.END], src[f.START : f.END])
            self.assertEqual(out[k][-256:], rows[f.JOINT])
        self.assertEqual(out[f.FREEZE][f.POLICY + 4 :], src[f.POLICY + 4 :])
        with self.assertRaises(ValueError):
            f.install(bytes(src), dict.fromkeys(f.MAPS, rows[f.JOINT]))

    def test_rollback_and_crossed_edits(self):
        raw = {k: [([1, 2], "one")] for k in f.ORDER}
        raw[f.JOINT] = raw[f.READ] = [([3, 2], "three")]
        raw[f.COPY] = [([1, 4, 2], "changed date")]
        m.validate(raw)
        for k, new in (
            (f.RESET, raw[f.READ]),
            (f.COPY, raw[f.READ]),
            (f.READ, raw[f.BASE]),
            (f.READ, raw[f.COPY]),
        ):
            with self.assertRaises(ValueError):
                m.validate(dict(raw, **{k: new}))
        with self.assertRaises(ValueError):
            m.validate(dict(raw, **{f.READ: raw[f.BASE], f.JOINT: raw[f.BASE]}))

    def test_trial_separation(self):
        self.assertFalse(set(report.milestones()) & set(report.old.milestones()))
        self.assertEqual(m.model.old.ROUTE, f.BASE)
        self.assertIsNot(m.old.model, m.model)
        for c in f.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 21)
            self.assertIn(
                m.old.trial.stage(c).marker(m.PANEL, f.BASE), jobs[0].requires
            )
            self.assertEqual(jobs[8].marker, m.trial.marker(c))
            self.assertEqual(jobs[17].marker, m.sessions.engine.marker(c))
            self.assertEqual(
                m.trial.stage(c).gain.head(f.BASE),
                m.old.trial.stage(c).gain.head(f.BASE),
            )
            self.assertTrue(
                all(
                    j.marker.is_relative_to(m.ROOT) and m.SCRIPT.name in j.command
                    for j in jobs
                )
            )
