import unittest

import dense_route_consensus as r


class Consensus(unittest.TestCase):
    def test_target(self):
        def path(x):
            return (x * x, (1 - x) ** 2)

        z = {
            r.v.REST: path(1),
            **dict(zip(r.ARMS, map(path, [0.8, 0.1, 0.5]), strict=True)),
        }
        self.assertEqual(r.wins(z, False), (True, False, False) * 2)
        self.assertEqual(r.wins(z, True), (False, True, False) * 2)
        z[r.v.FIT] = path(0.5)
        self.assertFalse(any(r.wins(z, False)))

    def test_require_all(self):
        def record(i):
            z = {
                r.v.REST: (1, 0),
                r.v.FIT: (i, 1 - i),
                **{k: (0.25, 0.25) for k in r.b.CONTROLS},
            }
            return [z] * len(r.t.FINAL), {r.v.FIT: i, r.v.JOINT: 0}

        meta = [("cards", 0, m, 1) for m in ("direct", "open")]
        run = [record(1)] * 2
        rows = list(r.paired(meta, [run] * 6))
        self.assertEqual(rows[-1][3:], (1, 0, 1, 0))
        self.assertEqual(rows[0][3:], (1, 0, 0) * 2)
        rows = list(r.paired(meta, [run] * 5 + [[record(0), record(1)]]))
        self.assertEqual(rows[-1][3:], (0, 0, 1, 0))
        self.assertEqual(rows[0][3:], (0, 0, 0) * 2)
        with self.assertRaises(ValueError):
            list(r.paired(meta[:1], [run[:1]] * 6))
        with self.assertRaises(ValueError):
            list(r.paired(meta, [run] * 5))
