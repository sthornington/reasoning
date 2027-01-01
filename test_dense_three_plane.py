import unittest
from types import SimpleNamespace

import numpy as np

import dense_three_plane_report as report

t = report.trial
f = t.fitted


class FinalState(unittest.TestCase):
    def test_probe(self):
        code = f.capture.program()
        self.assertLess(
            code.index("b.residual=r;"), code.index("r[i]+=b.value*b.output[i]")
        )
        self.assertEqual(f.capture.STRIDE - f.capture.old.ref.STRIDE, 4 * f.W)
        self.assertEqual(f.capture.old.N, 1248)

    def test_single_boundary(self):
        for kind in t.runner.KINDS:
            code = t.runner.program(kind)
            self.assertEqual(code.count("if(b.initial) b.write_plane(r.data());"), 1)
            self.assertLess(
                code.index("r[i]+=b.value*b.output[i]"),
                code.index("b.write_plane(r.data());"),
            )
            self.assertLess(
                code.index("b.write_plane(r.data());"),
                code.index("ggml_backend_tensor_set(t,r.data()"),
            )
            self.assertIn("if (!initial) return;", code)
            self.assertIn("sense_plane(x.data());", code)
            self.assertIn("bridge.initial=(step==0)", code)
        self.assertEqual(f.EXTRA, 45056)

    def test_matched(self):
        qs = [
            SimpleNamespace(group="g", side=0, direction=1, code=c)
            for c in ("word", "ab", "ba")
        ]
        np.testing.assert_equal(f.labels(qs), [1, -0.5, -0.5])
        for group in (qs[:2], qs + qs, []):
            with self.assertRaises(ValueError):
                f.labels(group)

    def test_code_and_vote(self):
        rng = np.random.default_rng(728)
        dst = np.eye(10)[-1]
        mean, code = np.eye(10)[2:4]
        axis = np.tile([1.0, -0.5, -0.5], 12)
        x = rng.normal(size=(len(axis), 10))
        x[:, 0] = 1
        x[:, 1] = axis
        guard = np.eye(10)[5:]
        delta = mean + axis[:, None] * code + 3 * dst
        residual, modes = f.directions(delta, axis, dst)
        np.testing.assert_allclose(modes, [mean, code], atol=1e-12)
        fits = f.solve(x, delta, axis, dst, guard)

        def update(a):
            m = fits[a]
            return (x @ m[:2].T) @ m[2:]

        for m in fits.values():
            self.assertEqual(m.shape, (4, 10))
            self.assertEqual(m.dtype, np.dtype("<f4"))
            np.testing.assert_allclose(guard @ m[:2].T, 0, atol=1e-6)
            np.testing.assert_allclose(m[2:] @ dst, 0, atol=1e-6)
        np.testing.assert_allclose(
            update(f.BOTH), update(f.MEAN) + update(f.CODE), atol=1e-6
        )
        np.testing.assert_allclose(
            update(f.FLIP), update(f.MEAN) - update(f.CODE), atol=1e-6
        )
        self.assertLess(
            np.linalg.norm(residual - update(f.BOTH)), 0.03 * np.linalg.norm(residual)
        )
        with self.assertRaises(ValueError):
            f.directions(delta, axis, dst * 0)

    def test_failure_buckets(self):
        q = SimpleNamespace(code="ab")
        for expected, tokens, text, done in [
            ("blank", [5, 2], " ", True),
            ("stop", [2], "", True),
            ("wrong", [1, 2], "B", True),
            ("format", [5, 2], "YES", True),
            ("unfinished", [5], "", False),
            ("other", [5, 2], "unrelated", True),
        ]:
            self.assertEqual(
                report.reason(q, ["uid", text, 1, done, None], tokens), expected
            )

    def test_schedule(self):
        jobs = list(f.capture.jobs()) + list(t.runner.jobs())
        for cut in f.CUTS:
            jobs.append(f.job(cut))
            for p in t.PANELS:
                block = list(t.jobs(p, cut))
                jobs.extend(block)
                self.assertEqual(block[-1].marker, t.marker(p, cut, t.RESET))
                for job in block:
                    self.assertIn(f.marker(cut), job.requires)
                    self.assertIn(t.prior.marker(p, cut, t.RESET), job.requires)
        self.assertEqual(len({j.marker for j in jobs}), 82)
        self.assertEqual(len({j.key for j in jobs}), 82)
