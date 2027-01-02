import unittest
from unittest.mock import patch

import dense_three_response_support_report as s

v, h, f = s.v, s.h, s.f


class SupportTest(unittest.TestCase):
    def test_group_does_not_receive_solution(self):
        first = ("Pick a tool", "A or B")
        other = (first[0], "different problem")
        after = (first[0], first[1] + "\nAction B\nResult 12")
        allowed = f.groups([(first, 7), (other, 8), (after, 0), (after, 2)])
        self.assertEqual(f.group(first), f.group(other))
        self.assertNotEqual(f.group(first), f.group(after))
        with patch.object(f, "supervision", return_value=([], allowed)):
            self.assertEqual(f.permitted(other), (7, 8))
            self.assertEqual(f.permitted(after), (0, 2))
            with self.assertRaises(ValueError):
                f.permitted(("unknown", "new problem"))
        with self.assertRaises(ValueError):
            f.group(("test", "q\nResult without call"))

    def test_mask_and_equal_margin(self):
        import numpy as np

        self.assertEqual(f.restrict(list(range(9)), (0, 2))[0], f.p.ACTIONS[2])
        with self.assertRaises(ValueError):
            f.restrict([1] * 9, (0, 1))
        rng = np.random.default_rng(131)
        x = rng.normal(size=(36, 8))
        y = rng.integers(2, size=(36, 9))
        y[:, 1] = y[:, 0]
        y[:, 2] = 1
        w = rng.normal(size=(9, 9))
        probe = rng.normal(size=(22, 8))
        for method, delta in f.correction(x, y):
            np.testing.assert_array_equal(delta[0], delta[1])
            old = f.m.predict(probe, w)
            new = f.m.predict(probe, w + delta)
            np.testing.assert_allclose(new, old + f.m.predict(probe, delta), atol=1e-12)
            np.testing.assert_allclose(
                old[:, 0] - old[:, 1], new[:, 0] - new[:, 1], atol=1e-12
            )

    def test_no_reuse_and_distinct_teacher(self):
        h.panel.stage().cohort().validate()
        known = set(v.base.stage().inputs(v.GPU))
        fresh = set(v.stage().inputs(v.GPU))
        self.assertEqual(len(fresh), 1152)
        self.assertFalse(fresh & known)
        self.assertEqual(len(set(v.stage().inputs(v.CPU))), 192)
        self.assertTrue(set(v.stage().inputs(v.CPU)) < fresh)
        self.assertEqual(
            len({s.reference(group, v.a.TEST[0]).ROOT for group in h.ALL}), 3
        )
        with self.assertRaises(ValueError):
            h.marker(h.FRESH, v.a.TRAIN)
        with self.assertRaises(ValueError):
            h.head(11, s.PRIMARY)

    def test_physical_inputs_and_restore(self):
        self.assertEqual(len(set(h.KEYS)), 12)
        for base in f.BASES:
            self.assertEqual(h.head(v.D, (base, h.RESET)), f.head(base, f.PLAIN))
        with (
            patch.object(h, "checked"),
            patch.object(v, "read", return_value={"digest": "ok"}),
            patch.object(v, "checksum"),
            patch.object(v.t.native, "built"),
            patch.object(v.a.t, "checked", return_value={v.a.z.EDGE: ({},)}),
        ):
            for i in range(len(v.ORDER) + 1):
                cfg = v.config(v.CPU, i)
                self.assertEqual(
                    (cfg["depth"], tuple(cfg["arm"])), v.stage().condition(v.CPU, i)
                )
                self.assertEqual(v.reader().marker(v.CPU, i), v.marker(v.CPU, i))
        jobs = list(v.jobs())
        self.assertEqual(len(jobs), 21)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertIn(v.marker(v.GPU, len(v.ORDER)), set(s.milestones()))
        self.assertEqual(jobs[-1].key, "portable-exit-available-teacher")
        self.assertTrue(
            all(h.marker(h.FRESH, panel) in jobs[-2].requires for panel in v.a.TEST)
        )

    def test_case_difference_is_paired(self):
        before = {(s.q.MATH, 0), (s.q.MATH, 1)}
        after = {(s.q.MATH, 1), (s.q.MATH, 2)}
        counts = s.changes(
            {
                s.BASE: before,
                s.PRIMARY: after,
                (f.z.BOOST, f.PLAIN): before,
                (f.z.BOOST, f.CONTROL): before,
            },
            3,
        )
        self.assertTrue(
            any(
                "gain | learned | pooled | original | 1 | 1 | 1 | 0" in line
                for line in counts
            )
        )
