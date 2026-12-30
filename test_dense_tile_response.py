from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import dense_tile_response as r
import dense_tile_response_report as report

i = r.i


class NativeCross(TestCase):
    def test_each_weight_test_requires_both_layer_count_and_mean(self):
        rows = {k: [{z: [0, 1] for z in r.ORDER} for _ in range(26)] for k in i.SMALL}
        for layer in rows[report.PAIR][:13]:
            layer[report.DIRECT][1] = 0
        self.assertTrue(all("Fail" in s for s in report.check(rows, report.DIRECT)))
        rows[report.PAIR][13][report.DIRECT][1] = 0
        self.assertTrue(all("Pass" in s for s in report.check(rows, report.DIRECT)))
        self.assertTrue(all("Fail" in s for s in report.check(rows, report.COMPACT)))
        rows[report.PAIR][-1][report.DIRECT][1] = 20
        self.assertTrue(all("Fail" in s for s in report.check(rows, report.DIRECT)))
        del rows[i.b.BASE]
        self.assertFalse(report.check(rows, report.DIRECT))

    def test_measurements_use_both_directions(self):
        self.assertEqual(len(i.ARMS), 8)
        jobs = list(i.jobs())
        for k in i.SMALL:
            directions = (k + "-weights", k + "-states")
            self.assertEqual(i.ARMS[directions[0]], (k, i.d.WIDE))
            self.assertEqual(i.ARMS[directions[1]], (i.d.WIDE, k))
            markers = {i.marker(key) for key in directions}
            self.assertEqual(set(r.job(k).requires), markers)
            self.assertTrue(markers <= {job.marker for job in jobs})
        self.assertIn("tap.inject && s%2==0", i.code())
        self.assertIn("state.inject=j<260", i.code())

    def test_verify_cross_and_rollback(self):
        with (
            TemporaryDirectory() as root,
            patch.object(i, "STRIDE", 57),
            patch.object(i, "VECTOR", 1),
        ):
            result, donor, base = [Path(root) / k for k in ("test", "donor", "base")]
            rows = [bytes([j]) * 57 for j in range(256)]
            original = b"".join(rows)
            base.write_bytes(original)
            donor.write_bytes(original)
            payload = original + b"".join(rows[::64]) * 2
            result.write_bytes(payload)
            self.assertEqual(i.verify(result, donor, base), 256 * 26)
            self.assertEqual(result.read_bytes(), original)
            for pos in (0, 1, 6, 57 * 256, 57 * 260, 57 * 264 - 1):
                bad = bytearray(payload)
                bad[pos] ^= 2
                result.write_bytes(bad)
                with self.assertRaises(ValueError):
                    i.verify(result, donor, base)

    def test_input_contrast_has_a_nonadditive_term(self):
        import numpy as np

        a = np.array([[1.0, 2.0, 3.0]])
        effects = r.decompose(a, a * 3, a * 4, a * 10)
        expected = (2, 6, 3, 7, 4, 9)
        for name, z in zip(r.ORDER, expected, strict=True):
            np.testing.assert_allclose(effects[name], a * z)
        with self.assertRaises(ValueError):
            r.decompose(a, a, a, a[:, 1:])
