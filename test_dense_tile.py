from unittest import TestCase

import dense_tile_report as report
import dense_tile_tail as tail
import dense_tile_trial as t

b, m = t.b, t.m


class TileCodec(TestCase):
    def test_all_bit_fields_and_external_reader(self):
        import numpy as np

        import bit_tensors

        gg = bit_tensors.library()
        rng = np.random.default_rng(3149)
        storage = rng.integers(0, 256, (9, 4, 110), dtype="u1")
        storage[:, :, 108:] = (
            rng.normal(size=(9, 4)).astype("<f2").reshape(9, 4, 1).view("u1")
        )
        levels, codes, d = m.unpack(storage)
        self.assertTrue(np.array_equal(m.pack(levels, codes, d), storage))
        w = gg.dequantize(storage.reshape(9, -1), gg.GGMLQuantizationType.Q3_K)
        self.assertTrue(
            np.array_equal(
                w.reshape(levels.shape),
                levels * (codes * np.repeat(d, 16, 1))[:, :, None],
            )
        )

    def test_signed_limits_and_zero_host(self):
        import numpy as np

        v = np.ones((3, 32, 16), dtype="i1")
        scale = np.zeros((3, 32), dtype="i1")
        scale[:, 16] = 20
        d = np.array([[1, 2], [-1, 2], [0, 2]], dtype="f")
        local = np.arange(16)
        selected = local.copy()
        selected[1] = 16
        raw, clipped = m.relocate((v, scale, d), local, selected)
        a, s, h = m.unpack(raw)
        self.assertEqual(s[:, 1].tolist(), [31, -32, 0])
        self.assertEqual(clipped, 3)
        self.assertTrue(np.array_equal(h, d[:, :1]))
        self.assertTrue(np.array_equal(a, v[:, selected]))
        self.assertTrue((s[:, selected != 16] == 0).all())

    def test_ranking_and_exchange_controls(self):
        import numpy as np

        local = np.array([1, 3, 5])
        scores = np.array([5, 3, 4, 1, 0, 2])
        self.assertEqual(m.select(scores, local).tolist(), [1, 0, 2])
        self.assertEqual(m.select(scores, local, 1).tolist(), [1, 0, 5])
        self.assertEqual(m.select(scores, local, 0).tolist(), local.tolist())
        with self.assertRaises(ValueError):
            m.select(scores, local, 4)
        with self.assertRaises(ValueError):
            m.select(scores, local[::-1])

    def test_shifts_preserve_pooled_terms(self):
        import numpy as np

        rng = np.random.default_rng(285)
        x = rng.normal(size=(512, 16))
        clean, bad = m.changes(x, False), m.changes(x, True)
        for true, wrong, ref in zip(clean, bad, m.f.e.views(x)[4:], strict=True):
            self.assertTrue(np.array_equal(true, ref))
            self.assertFalse(np.array_equal(wrong, true))
            self.assertTrue(np.allclose(true.sum(0), wrong.sum(0)))
        self.assertTrue(
            np.allclose(
                clean[-1].reshape(-1, 4, 16).sum(0), bad[-1].reshape(-1, 4, 16).sum(0)
            )
        )
        self.assertAlmostEqual(m.energy(clean, np.ones(16)).sum(), 1)

    def test_actual_projection_uses_the_encoded_weights(self):
        import numpy as np

        x = np.ones((256, 4), dtype="f")
        w = np.arange(12, dtype="f").reshape(3, 4)
        selected = np.array([2, 0])
        before, after = t.check.effects(x, w, w[:, selected] + 2, selected)
        self.assertTrue(np.array_equal(before, x[:, selected] @ w[:, selected].T))
        self.assertTrue(np.array_equal(after - before, np.full_like(before, 4)))
        with self.assertRaises(ValueError):
            t.check.effects(x, w, w[:, selected], np.array([1, 1]))


class Deployments(TestCase):
    def test_tail_contributions_include_interactions(self):
        import numpy as np

        wide, start, edit = np.random.default_rng(142).normal(size=(3, 64, 6, 12))
        rows = np.array(tail.terms(wide, start, edit, 5))
        ref = tail.differences(wide, 5)

        def loss(x):
            return np.sum((tail.differences(x, 5) - ref) ** 2, axis=(1, 2)) / np.sum(
                ref**2, axis=(1, 2)
            )

        np.testing.assert_allclose(rows.sum(0), loss(edit) - loss(start))
        np.testing.assert_allclose(tail.terms(wide, edit, start, 5), -rows)
        with self.assertRaises(ValueError):
            tail.terms(wide * 0, start, edit, 5)

    def test_crosses_change_only_the_six_selected_projections(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        specs = SimpleNamespace(HIDDEN=2, WIDTH=256, PACKED=2)
        with TemporaryDirectory() as folder, patch.object(b, "f", specs):
            offsets = {k: 2 + 7 * i for i, k in enumerate(sorted(tail.TAIL))}
            self.assertEqual(tail.validate_ranges(offsets), 4)
            with self.assertRaises(ValueError):
                tail.validate_ranges(dict.fromkeys(offsets, 2))
            files = [Path(folder) / str(n) for n in range(3)]
            base, edit, donor = files
            base.write_bytes(bytes(61))
            edit.write_bytes(base.read_bytes())
            donor.write_bytes(bytes(range(61)))
            tail.swap(edit, donor, offsets)
            self.assertEqual(
                edit.read_bytes(),
                bytes(
                    i if any(p <= i < p + 4 for p in offsets.values()) else 0
                    for i in range(61)
                ),
            )
            tail.swap(edit, base, offsets)
            self.assertEqual(edit.read_bytes(), base.read_bytes())
        jobs = list(tail.jobs())
        self.assertEqual(len(jobs), 7)
        for job in jobs[1:]:
            self.assertIn(tail.READY, job.requires)

    def test_propagation_chain_and_readout(self):
        from pathlib import Path
        from struct import pack
        from tempfile import TemporaryDirectory

        trace = report.trace
        jobs = list(trace.jobs())
        self.assertEqual(len(jobs), 6)
        for i, job in enumerate(jobs):
            self.assertEqual(job.marker, trace.marker(trace.ORDER[i]))
            if i:
                self.assertIn(jobs[i - 1].marker, job.requires)
        self.assertEqual(trace.model(t.BASE), trace.model(t.RESET))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.bin"
            with path.open("wb") as out:
                out.truncate(256 * trace.c.trace.STRIDE)
                for j in (0, 255):
                    for idx in (51, 52):
                        out.seek(j * trace.c.trace.STRIDE + idx * 3072 * 4)
                        out.write(pack("f", float(idx + j)))
            self.assertEqual(trace.vectors(path, 25), t.v.vectors(path, 0))
            self.assertEqual(trace.vectors(path, "normalized")[-1][0], 307)

    def test_pairing_gate_checks_average_and_layer_direction(self):
        rows = [
            {arm: [[0.0, 0.2], [0.0, 0.2], [0.0, 0.0]] for arm in t.check.ORDER}
            for _ in range(26)
        ]
        for layer in rows[:13]:
            layer[m.PAIR][1][1] = 0.1
        self.assertFalse(report.projected(rows)[2])
        rows[13][m.PAIR][1][1] = 0.1
        self.assertTrue(report.projected(rows)[2])
        rows[-1][m.PAIR][1][1] = 2.0
        self.assertFalse(report.projected(rows)[2])
        for layer in rows:
            layer[m.SHIFT][1][1] = 0.05
        self.assertFalse(report.projected(rows)[2])

    def test_count_teacher_wins_by_identity(self):
        self.assertEqual(
            report.compare({1, 2, 3}, {1, 4}, {2, 4, 5}), (3, 3, 1, 2, 2, 1, 1)
        )

    def test_real_files_and_rollbacks(self):
        self.assertEqual(b.p.PARAMS, 2631564288)
        self.assertEqual(b.p.SIZE, 1258392480)
        self.assertEqual(m.COUNT, 368)
        self.assertEqual(m.LIVE, 522)
        self.assertEqual(b.path(t.BASE), b.p.paths(b.p.LOCAL)[0])
        self.assertIn(b.DONE, t.check.job().requires)
        for mode in (t.v.TOOLS, t.v.THINK):
            jobs = list(t.jobs(mode))
            self.assertEqual(len(jobs), 4)
            for j, job in enumerate(jobs):
                arm = t.ORDER[j]
                self.assertEqual(job.marker, t.marker(arm, mode))
                self.assertIn(t.marker(t.BASE, mode), job.requires)
                if j:
                    self.assertIn(jobs[j - 1].marker, job.requires)
                if mode == t.v.THINK:
                    self.assertIn(t.marker(t.RESET, t.v.TOOLS), job.requires)
