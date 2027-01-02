import unittest

import numpy as np

import dense_reasoning_swap_analysis as analysis
import dense_reasoning_transport as t
import dense_reasoning_transport_trace as tr


class Recovery(unittest.TestCase):
    def test_prefix_alignment(self):
        self.assertEqual(
            tr.row_inputs([8, 9, 10, 11], [10, 11, 2]),
            [[8, 9], [8, 9, 10], [8, 9, 10, 11]],
        )
        self.assertEqual(tr.row_inputs([8, 9], [2]), [[8, 9]])
        with self.assertRaises(ValueError):
            tr.row_inputs([8, 9], [7, 2])
        program = tr.source()
        self.assertIn("row<744", program)
        self.assertNotIn("donors[", program)
        self.assertNotIn("std::cin>>a", program)

    def test_actual_training_data_only(self):
        rng = np.random.default_rng(353)
        train = rng.normal(size=(96, 8)).astype(np.float32)
        validation = rng.normal(size=(48, 8)).astype(np.float32)
        map_ = np.eye(8) + rng.normal(size=(8, 8)) * 0.11
        delta = rng.normal(size=(17, 8)).astype(np.float32)
        learned = t.proposals(train, train @ map_, delta)
        self.assertEqual(tuple(learned), t.ARMS)
        self.assertTrue(np.array_equal(delta, learned[t.NATIVE]))
        self.assertAlmostEqual(
            float(np.linalg.norm(learned[t.PAIRED] - delta)),
            float(np.linalg.norm(learned[t.SHAM] - delta)),
            places=5,
        )
        errors = {
            k: analysis.relative((validation @ map_) @ delta.T, validation @ v.T)
            for k, v in learned.items()
        }
        self.assertLess(errors[t.PAIRED], 0.25 * min(errors[t.NATIVE], errors[t.SHAM]))
        self.assertFalse(t.adjust(train, train, delta).any())
        self.assertTrue(np.isfinite(t.adjust(train * 0, train, delta)).all())
        with self.assertRaises(ValueError):
            t.adjust(train, train[1:], delta)

    def test_held_margin_direction_and_pair_count(self):
        base = np.zeros((48, 4))
        updated = base.copy()
        updated[::2, 2] = 1
        updated[1::2, 2] = -1
        updated[:3, 1] = 1
        updated[:3, 0] = 14
        self.assertEqual(
            analysis.summarize(base, updated), [0.0, 0.0, 0.0, 0, 0, 3, 0, 1, 3]
        )
        updated[1::2, 2] = -0.5
        self.assertEqual(analysis.summarize(base, updated)[3], 24)
        for invalid in (base[:-1], np.zeros((48, 3))):
            with self.assertRaises(ValueError):
                analysis.summarize(base, invalid)
        with self.assertRaises(ValueError):
            analysis.relative(np.zeros(8), np.zeros(8))

    def test_identity_and_queue(self):
        work = [*tr.probe.jobs(), analysis.job(), *tr.jobs(), *t.jobs()]
        self.assertEqual(len(work), 12)
        self.assertEqual(len({k.marker for k in work}), len(work))
        seen = set()
        for j in work:
            self.assertTrue(
                all(k in seen for k in j.requires if k in {v.marker for v in work})
            )
            seen.add(j.marker)
        self.assertNotEqual(t.runtime().ROOT, t.e.ROOT)
        self.assertEqual(t.runtime().ARMS, t.ARMS)
        self.assertNotIn(t.PAIRED, t.e.ARMS)
        self.assertEqual(t.runtime().pack.MAIN, t.e.pack.MAIN)
