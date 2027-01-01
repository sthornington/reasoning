import struct
import unittest
from collections import Counter
from itertools import product

import dense_three_logic_trial as trial

profile, t = trial.profile, trial.t


class TestMatchedSignals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qs = trial.panel.generate(52356931)[trial.panel.s.TEST]

    def test_all_truth_tables(self):
        self.assertEqual(
            Counter(profile.classify(bits) for bits in product((-1, 1), repeat=4)),
            {
                "right": 1,
                "inverse": 1,
                "rule": 2,
                "premise": 2,
                "constant": 2,
                "mixed": 8,
            },
        )
        self.assertEqual(profile.classify((1, -1, -1, 1)), "right")
        self.assertEqual(profile.classify((-1, 1, -1, 1)), "rule")
        self.assertEqual(profile.classify((0, 1, 1, 1)), "invalid")
        self.assertRaises(ValueError, profile.classify, (1, 2, 1, 1))

    def test_swapped_mean_and_difference(self):
        qs = self.qs
        native = [float(i) for i in range(len(qs))]
        swapped = trial.paired(qs, native, trial.SWAP)
        diff = trial.paired(qs, native, trial.DIFFERENCE)
        shared = trial.paired(qs, native, trial.SHARED)
        self.assertEqual(trial.paired(qs, swapped, trial.SWAP), native)
        for i, q in enumerate(qs):
            other = qs[int(swapped[i])]
            self.assertEqual(
                (q.group, q.direction, q.code, 1 - q.side),
                (other.group, other.direction, other.code, other.side),
            )
            self.assertEqual(diff[i] + shared[i], i)
            self.assertEqual(shared[i] - diff[i], swapped[i])
        self.assertRaises(ValueError, trial.paired, qs, native[:-1], trial.SHARED)
        self.assertRaises(ValueError, profile.indices, qs[1:] + qs[-1:])

    def test_profile_matches_codes(self):
        qs = self.qs
        rows = [[q.uid, q.answer, 2, True, "direct"] for q in qs]
        self.assertEqual(Counter(profile.profile(qs, rows).values()), {"right": 288})
        for q, r in zip(qs, rows, strict=True):
            r[1] = trial.panel.s.CODES[q.code][q.direction]
        self.assertEqual(Counter(profile.profile(qs, rows).values()), {"rule": 288})

    def test_trace(self):
        req = [[0, 0], [1, struct.unpack("<I", struct.pack("<f", 0.5))[0]]]
        steps = [(-2.0, -2.0), (3.0, 0.5), (-2.0, -2.0)]
        self.assertEqual(trial.verify_trace(steps, [0], req), [-2.0, 3.0])
        self.assertRaises(ValueError, trial.verify_trace, steps, [1], req)
        self.assertRaises(ValueError, trial.verify_trace, steps, [0], req[:1] * 2)
        self.assertIn("bridge.patch=use && step==0", trial.program())

    def test_actual_weight_edit(self):
        head = t.b.VECTOR.pack(0, 1, 2, 3, *([0.75] * 2816)) + b"unchanged"
        muted = trial.edit(head, trial.DROP)
        self.assertFalse(any(t.b.VECTOR.unpack_from(muted)[4:]))
        self.assertTrue(muted.endswith(b"unchanged"))
        self.assertEqual(
            trial.edit(trial.edit(head, trial.REVERSE), trial.REVERSE), head
        )
        self.assertRaises(ValueError, trial.edit, head, trial.SWAP)
        self.assertEqual(trial.path(trial.BASE), trial.path(trial.RESET))
        jobs = list(trial.jobs())
        self.assertTrue(all(jobs[1].marker in j.requires for j in jobs[2:]))

    def test_rule_offset_and_interaction(self):
        import dense_three_logic_report as r

        self.assertEqual(r.split([4, -4, 2, -2]), (False, True, 3, 1))
        self.assertEqual(r.split([2, -2, -2, 2]), (True, True, 0, 2))
        self.assertEqual(r.split([-2, 2, 2, -2]), (False, False, 0, -2))
        signs = [1 if q.answer in ("A", "YES") else -1 for q in self.qs]
        self.assertEqual(set(r.measure(self.qs, signs).values()), {(True, True, 0, 1)})
        self.assertRaises(ValueError, r.measure, self.qs, signs[:-1])
