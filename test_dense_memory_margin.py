import unittest

import dense_memory_margin as m


class Thresholds(unittest.TestCase):
    def test_measures(self):
        a = [(2, 5), (2, 1), (m.YES, 2), (m.YES, 1)]
        b = [(2, 4), (2, 1), (m.YES, 4), (2, 1)]
        out = m.summarize(a, b, [m.YES, m.NO, m.YES, m.YES], 2.5)
        self.assertEqual(
            [
                out[k]
                for k in (
                    "direction",
                    "median",
                    "emitted",
                    "original",
                    "shifted",
                    "equal",
                    "lost",
                )
            ],
            [1, 3, 1, 0, 1, 1, 1],
        )
        self.assertEqual(
            m.summarize(a, b, [m.YES, m.NO, m.YES, m.YES], 1)["shifted"], 0
        )
        self.assertEqual(
            m.summarize(a, b, [m.YES, m.NO, m.YES, m.YES], 4)["shifted"], 0
        )
        with self.assertRaises(ValueError):
            m.summarize(a, b, [m.YES, m.NO], 0)

    def test_offset(self):
        arrays = tuple(
            {k: [(2, y) for y in x] for k in m.trial.RULES} for x in ([1, 4], [9, 2])
        )
        self.assertEqual(set(m.offsets(arrays).values()), {3})
        results = {k: {"shifted": 1} for k in m.trial.RULES}
        results["values"] = {"shifted": 49, "original": 45, "lost": 0}
        self.assertTrue(m.qualifies(results))
        results["values"]["lost"] = 1
        self.assertFalse(m.qualifies(results))
