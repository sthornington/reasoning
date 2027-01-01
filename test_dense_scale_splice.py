"""Check exact file surgery, boundary recording and reciprocal causal accounting."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import dense_scale_splice_report as report
from binding_portable import checksum

e = report.evaluation
n = e.capture
d = n.d


class SpliceTests(TestCase):
    def test_exchange(self):
        with TemporaryDirectory() as root:
            a, b, h, undo = (
                Path(root) / name for name in ("a", "b", "hybrid", "restored")
            )
            a.write_bytes(bytes(range(44)))
            b.write_bytes(bytes(reversed(range(44))))
            sites = [(0, 3), (10, 7), (17, 5), (41, 3)]
            self.assertEqual(d.exchange(a, b, h, sites, checksum(b)), checksum(h))
            self.assertEqual(
                h.read_bytes(),
                bytes(
                    i if i < 3 or 10 <= i < 22 or 41 <= i else 43 - i for i in range(44)
                ),
            )
            self.assertEqual(d.exchange(b, h, undo, sites, checksum(h)), checksum(b))
            self.assertRaises(ValueError, d.exchange, a, b, h, sites, checksum(a))
            self.assertRaises(ValueError, d.exchange, a, b, b, sites, checksum(b))
            for invalid in ([], [(1, 0)], [(39, 8)], [(4, 7), (10, 1)]):
                with self.assertRaises(ValueError):
                    list(d.segments(44, invalid))

    def test_extraction(self):
        z = n.z
        unit = z.WIDTH * 4
        inputs = b"a" * n.UNIT + b"b" * n.UNIT + b"c" * (n.UNIT * (len(z.f.LAYERS) - 2))
        tail = b"".join(bytes([i]) * unit for i in range(15))
        blob = inputs + tail + bytes(z.c.trace.REC.size)
        selection = [0, 2, 4, 9, 11, 14]
        result = n.compact(blob, selection)
        self.assertEqual(len(result), 3 * n.UNIT)
        self.assertEqual(result[: 2 * n.UNIT], inputs[: 2 * n.UNIT])
        self.assertEqual(list(result[2 * n.UNIT :: unit]), selection)
        self.assertRaises(ValueError, n.compact, blob, selection[:-1] + [15])

    def test_boundary_match(self):
        with (
            TemporaryDirectory() as root,
            patch.object(n.z, "N", 2),
            patch.object(n, "UNIT", 4),
        ):
            a, b = Path(root) / "a", Path(root) / "b"
            a.write_bytes(bytes(24))
            b.write_bytes(bytes(16) + b"t" + bytes(7))
            n.compare(a, b, 0)
            self.assertRaises(ValueError, n.compare, a, b, 1)

    def test_error_resampling(self):
        import numpy as np

        rng = np.random.default_rng(45)
        x, y = rng.normal(size=(2, 2, 6, 48, 7))
        for a in (x, y):
            a[:, :2, 1::2] = a[:, :2, ::2]
        parts = e.terms(x, y)
        ones = np.ones((1, 24))
        np.testing.assert_allclose(
            e.ratios(parts, (ones, ones))[0], e.prior.differences(x, y), atol=1e-13
        )
        for original in (False, True):
            q, v = e.count_draws(original, draws=32)
            self.assertEqual(q.shape, (32, 24))
            for counts in (q, v):
                np.testing.assert_array_equal(counts.sum(axis=1), 24)
            if original:
                np.testing.assert_array_equal(v[:, ::2], v[:, 1::2])
            got = e.ratios(parts, (q, v))
            for i in range(len(got)):
                a, b = (np.repeat(np.arange(24), k[i]) for k in (q, v))

                def sample(values, a=a, b=b):
                    return np.stack(
                        [
                            np.take(row, (2 * idx[:, None] + [0, 1]).ravel(), axis=1)
                            for row, idx in zip(values, (a, b), strict=True)
                        ]
                    )

                np.testing.assert_allclose(
                    got[i], e.prior.differences(sample(x), sample(y)), atol=1e-13
                )

    def test_gates(self):
        values = {"joint7": 4, "carry7": 8, "restore7": 5, "inject7": 6}
        good = report.effects(values, 7)
        self.assertEqual(good, (3, 2, 1, 0.75))
        self.assertEqual(report.passes([good, good]), (True, True))
        self.assertEqual(
            report.passes([good, report.effects(values | {"inject7": 2}, 7)]),
            (False, True),
        )
        self.assertEqual(
            report.passes([good, report.effects(values | {"restore7": 7}, 7)]),
            (True, False),
        )
        self.assertEqual(report.effects(values | {"joint7": 9}, 7)[3], None)
        self.assertRaises(ValueError, report.passes, [good])

    def test_token_diagnostic(self):
        rows = [[0] * 8 + [1, 1.0] for _ in range(96)]
        targets = [1] * 96
        for i in (0, 3, 49, 48):
            targets[i] = 2
        self.assertEqual(e.outcomes(rows, targets), [46, 22, 46, 23])
        self.assertRaises(ValueError, e.outcomes, rows[:-1], targets)

    def test_dependencies(self):
        jobs = list(n.jobs())
        self.assertEqual([x.marker for x in jobs[2:]], list(e.job().requires))
        self.assertEqual(len(set(n.ORDER)), 10)
        for m, (donor, body) in d.SOURCES.items():
            for parent in (donor, body):
                self.assertLess(n.ORDER.index(parent), n.ORDER.index(m))
        self.assertEqual(len(list(report.trial.jobs())), 25)
        for job in report.trial.jobs():
            self.assertIn(e.READY, job.requires)
        self.assertTrue(all(a in d.REFS and b in d.ARMS for a, b in report.contrasts()))
