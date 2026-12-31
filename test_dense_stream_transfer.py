"""Tests for moving frozen factors to another deployment within a model family."""

import unittest
from types import SimpleNamespace

import dense_stream_transfer as transfer

t = transfer


class FrozenTests(unittest.TestCase):
    def test_retained_blocks_in_storage_order(self):
        import numpy as np

        drop = list(range(0, 20, 2))
        ids = t.indices(drop)
        self.assertEqual(len(ids), 5888)
        self.assertTrue(np.array_equal(ids[:256], np.arange(256, 512)))
        self.assertEqual(ids[-1], 8447)
        for bad in (
            drop[::-1],
            drop[:-1],
            drop[:-1] + [16],
            drop[:-1] + [33],
            [-1] + drop[1:],
        ):
            with self.assertRaises(ValueError):
                t.indices(bad)

    def test_validate_packed_correspondence_before_restricting_output(self):
        import numpy as np

        k = t.SMALL[0]
        cuts = [{"scores": {k: {"drop": list(range(10))}}}]
        key = "blk.0.ffn_gate.weight"
        packed = np.arange(8448, dtype=np.uint16).reshape(1, 1, 8448, 1)
        source = SimpleNamespace(data=packed, tensor_type=4)
        dst = SimpleNamespace(data=packed[:, :, 2560:].copy(), tensor_type=4)
        self.assertTrue(
            np.array_equal(
                t.selection(k, key, dst, source, cuts), np.arange(2560, 8448)
            )
        )
        with self.assertRaises(ValueError):
            t.selection(k, "blk.0.attn_q.weight", dst, source, cuts)
        dst.data[0, 0, 12, 0] += 1
        with self.assertRaises(ValueError):
            t.selection(k, key, dst, source, cuts)
        dst.tensor_type = 5
        with self.assertRaises(ValueError):
            t.selection(k, key, dst, source, cuts)

    def test_narrowed_inputs_keep_recipient_normalization(self):
        import numpy as np

        rng = np.random.default_rng(9)
        raw = rng.normal(size=(11, 3072))
        raw[:, 1024:1280] *= 3
        gain = rng.normal(size=3072)
        full = t.plan.reads(raw, gain, 1e-5)
        x, y, s = t.features(raw, gain, 1e-5, 4)
        self.assertTrue(np.allclose(y, full[:, 1024:1280]))
        self.assertTrue(
            np.allclose(x, np.delete(full, np.s_[1024:1280], axis=1) * s[:, None])
        )
        self.assertTrue(np.all(s > 1.0))

    def test_direction_and_magnitude_are_independent(self):
        entry = {
            t.fold.ZERO: [0.0] * 8,
            t.r.TRUE: [0.2] * 8,
            t.r.SHAM: [0.17] * 8,
            t.r.STATE: [0.19] * 8,
        }
        data = {k: {key: entry for key in t.local.NAMES} for k in t.fold.LAYOUTS}
        ref = {k: {t.r.TRUE: [0.4] * 7 + [0.41]} for k in data}
        entry[t.r.SHAM][4] = 0.2
        entry[t.r.STATE][0] = 1
        _, wins, score = t.summarize(data, ref)
        self.assertEqual(score, [[3, 3], [3, 3]])
        self.assertEqual(wins[t.fold.LAYOUTS[0]], [0, 127, 127, 127])
        entry[t.fold.ZERO][0] = 0.01
        with self.assertRaises(ValueError):
            t.summarize(data, ref)
        entry[t.fold.ZERO][0] = 0.0
        entry[t.r.STATE][-1] = float("nan")
        with self.assertRaises(ValueError):
            t.summarize(data, ref)
        entry[t.r.STATE][-1] = 0.0
        data[t.fold.LAYOUTS[0]].popitem()
        with self.assertRaises(ValueError):
            t.summarize(data, ref)

    def test_requires_saved_reference_and_matching_histories(self):
        jobs = {job.marker: job for job in t.jobs()}
        self.assertEqual(len(jobs), 4)
        for k in t.ORDER:
            prereqs = jobs[t.marker(k)].requires
            self.assertIn(t.local.DONE, prereqs)
            self.assertIn(t.manifest(k), prereqs)
            for layout in t.fold.LAYOUTS:
                self.assertIn(t.fold.marker(layout), prereqs)
        with self.assertRaises(ValueError):
            t.marker("fresh")
