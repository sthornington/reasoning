import unittest

import dense_value_sites as sites


class TestValueSites(unittest.TestCase):
    def records(self):
        row = [1.0, 0.0, 0.0] * 28
        indices = [1, 3, 61] * 25
        return [row + [0] + indices for _ in range(192)], [row] * 192, [indices] * 192

    def test_verify_all_controls_and_positions(self):
        rows, ref, idx = self.records()
        a, changed = sites.decode(rows, ref, idx)
        self.assertEqual(changed, 0)
        self.assertEqual(len(a), 2)
        self.assertEqual(tuple(a[0]), sites.MODES)
        rows[-1][-2] += 1
        with self.assertRaises(ValueError):
            sites.decode(rows, ref, idx)
        rows[-1][-2] = 1
        with self.assertRaises(ValueError):
            sites.decode(rows, ref)
        rows, ref, idx = self.records()
        for j in (0, 6, 12, 42, 48, 54):
            rows[0][j] += 1
            with self.assertRaises(ValueError):
                sites.decode(rows, ref, idx)
            rows[0][j] -= 1

    def test_necessity_is_distinct_from_sufficiency(self):
        cases = {k: (set(), set()) for k in sites.MODES}
        full = (set(range(20)), set(range(23, 29)))
        cases.update(donor=full, selected=full, remainder=full)
        self.assertEqual(sites.decision(cases), (True, False))
        cases["remainder"] = (set(range(8)), set())
        self.assertEqual(sites.decision(cases), (True, True))
        cases["selected"] = (set(range(20)), set(range(10)))
        self.assertEqual(sites.decision(cases), (False, True))
        cases.update(rotated=full, selected=full)
        self.assertEqual(sites.decision(cases), (False, True))
        cases.update(rotated=(set(), set()), exchanged=full)
        self.assertEqual(sites.decision(cases), (False, True))
