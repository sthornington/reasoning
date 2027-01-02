import struct
import unittest
from unittest.mock import patch

import numpy as np

import dense_three_key_stop_outcomes as r

s, fit, z = r.s, r.fit, r.z


class StopTests(unittest.TestCase):
    def test_revision_native(self):
        code = s.program(s.RUNNER.TOOLS)
        self.assertEqual(code.count("int record[]={prior,natural"), 1)
        self.assertIn("bridge.choose(p,prior)==natural", code)
        self.assertNotIn("bridge.choose(p,best)", code)
        self.assertRaises(ValueError, s.program, s.RUNNER.LOGIC)

    def test_event(self):
        seq = [1, 17, 210, 211, 212, s.old.FACT_TOKEN, 4061, 210]
        record = [
            99,
            2,
            211,
            211,
            211,
            22,
            2,
            3,
            len(seq),
            1,
            0.92,
            0.25,
            0.1,
            0.53,
            12.0,
            2.0,
            1.0,
            0.53,
        ]
        s.validate(record, seq, 3, 211, 1)
        s.validate(record, seq, 3, 211, 3)
        for pos, bad in (
            (1, 9),
            (2, 212),
            (3, 212),
            (6, 5),
            (7, 1),
            (8, 6),
            (9, 0),
            (10, 0.2),
            (13, 0.12),
            (15, 44),
            (16, -44),
        ):
            altered = record.copy()
            altered[pos] = bad
            self.assertRaises(ValueError, s.validate, altered, seq, 3, 211, 1)
        self.assertRaises(ValueError, s.validate, record, seq, 3, 211, 2)
        self.assertRaises(ValueError, s.validate, record, seq, 3, 211, 0)

    def test_proper_prefix(self):
        early = [s.old.FACT_TOKEN, 4061, 37, 2]
        final = [*early[:-1], 101, 2]
        self.assertTrue(r.audit.shortfall(final, early))
        self.assertFalse(r.audit.shortfall(early, final))
        self.assertFalse(r.audit.shortfall(final, final))
        self.assertFalse(r.audit.shortfall(final, early[:-1]))
        self.assertFalse(r.audit.shortfall([999, *final[1:]], early))

    def test_jobs(self):
        items = [s.build_job(), *(s.job(c) for c in s.CUTS), fit.job()]
        for p in z.PANELS:
            jobs = list(z.jobs(p))
            self.assertEqual(len(jobs), 5)
            for j, arm in zip(jobs, z.ORDER, strict=True):
                self.assertIn(fit.READY, j.requires)
                self.assertIn(z.prior.marker(p, s.w.FULL), j.requires)
                self.assertIn(j.marker, set(r.milestones()))
                self.assertEqual(j.command[-2:], (p, arm))
            items.extend(jobs)
        self.assertEqual(len(items), len({j.key for j in items}))
        self.assertEqual(len(items), len({j.marker for j in items}))
        for c in s.CUTS:
            self.assertIn(s.marker(c), fit.job().requires)
            self.assertIn(s.marker(c), set(r.audit.milestones()))

    def test_exact_edit(self):
        data = bytearray(870288)
        struct.pack_into("<iff", data, fit.layout.f.POLICY, 36, s.THRESHOLD, 48)
        struct.pack_into("<ii", data, fit.layout.START + fit.D * 4, 5, 0)
        raw = bytes(data)
        edit = np.stack([np.ones(fit.D), -np.ones(fit.D)]).astype("<f4").tobytes()
        after = fit.replace(raw, edit)
        self.assertEqual(fit.extract(after), edit)
        self.assertEqual(len(raw), len(after))
        self.assertEqual(fit.replace(after, fit.extract(raw)), raw)
        self.assertRaises(ValueError, fit.replace, raw[:-1], edit)
        self.assertRaises(ValueError, fit.replace, raw, b"")
        self.assertRaises(
            ValueError, fit.replace, raw, struct.pack("<f", np.nan) + edit[4:]
        )

    def test_shared_score(self):
        rng = np.random.default_rng(168)
        x = rng.normal(size=(48, 16))
        y = rng.normal(size=(48, 2))
        correction = fit.solve(x, y)
        np.testing.assert_allclose(
            correction,
            np.linalg.solve(x.T @ x + np.eye(16) * fit.RIDGE, x.T @ y),
            atol=1e-10,
        )
        before = rng.normal(size=(2, 16))
        after = fit.perturb(before, correction[:, 0])
        predicted = x @ after.T
        np.testing.assert_allclose(predicted.sum(1), (x @ before.T).sum(1), atol=2e-6)
        np.testing.assert_allclose(
            predicted[:, 0] - predicted[:, 1],
            x @ (before[0] - before[1] + correction[:, 0]),
            atol=2e-6,
        )
        self.assertRaises(ValueError, fit.solve, x, y[:-1])
        self.assertRaises(ValueError, fit.perturb, before, y)

    def test_out_of_order(self):
        files = {z.marker(z.TOOLS, fit.ALIGN)}
        with patch("pathlib.Path.is_file", lambda p: p in files):
            self.assertRaises(ValueError, r.available, z.TOOLS)
            files.add(z.marker(z.TOOLS, fit.BASE))
            self.assertEqual(r.available(z.TOOLS), [fit.BASE, fit.ALIGN])
