import unittest

import numpy as np

import dense_three_detour_errors as routes
import dense_three_slope_fit as slopes


class SlopeTests(unittest.TestCase):
    def test_tied_votes_and_gradient(self):
        rng = np.random.default_rng(9012)
        ids = rng.permutation(64).reshape(-1, 4)
        y, change = rng.normal(size=(2, 64))
        v = rng.choice([-1.0, 0.0, 1.0], size=64)
        target = np.full_like(y, 0.5)
        for mode in slopes.EDITS[1:]:
            args = v, target, (mode, ids)
            _, grad = slopes.loss(y, *args)
            a, b = [slopes.loss(y + step * change, *args)[0] for step in (1e-5, -1e-5)]
            self.assertAlmostEqual((a - b) / 2e-5, grad @ change, places=6)
            if mode != slopes.SCALE:
                tied = slopes.loss(y, np.ones_like(y), target, (mode, ids))
                regular = slopes.loss(y, np.ones_like(y), target, None)
                self.assertEqual(tied[0], regular[0])
                np.testing.assert_array_equal(tied[1], regular[1])

    def test_match(self):
        # The two changes clear the pair margin but the high and low ranges overlap.
        y = np.array([-2.0, 0.8, -0.6, 2.0])
        v = np.array([-1.0, -1.0, 1.0, 1.0])
        args = y, v, np.full_like(y, 0.5)
        ids = np.arange(4).reshape(1, 4)
        mean = slopes.loss(*args, None)[0]
        self.assertEqual(slopes.loss(*args, (slopes.PAIRS, ids))[0], mean)
        self.assertGreater(slopes.loss(*args, (slopes.ALL, ids))[0], mean)
        self.assertEqual(slopes.loss(*args, (slopes.SCALE, ids))[0], mean * 9)
        self.assertIsNot(slopes.model.engine, slopes.earlier.model.engine)
        self.assertIsNot(slopes.fit, slopes.earlier.fit)
        for a, b in zip(slopes.earlier.jobs(), slopes.jobs(), strict=True):
            self.assertIn(a.marker, b.requires)
            self.assertNotEqual(a.marker, b.marker)
            self.assertEqual(b.marker, slopes.fit.marker(b.command[-1]))

    def test_reachability(self):
        d = routes.data
        qs = d.questions()[d.section(d.ROAD)]
        for mode in range(5):
            outputs = []
            for q in qs:
                open_route = [q.side, 1 - q.side, 1, 0, 0][mode]
                text = d.s.CODES[q.code][int(q.direction != open_route)]
                outputs.append([q.uid, text, 1, mode != 4, None])
            counts = routes.breakdown(qs, outputs)
            for vals in routes.formats(qs, outputs).values():
                self.assertEqual(
                    vals, [0, 0, 0, 384] if mode == 4 else [128, 256, 0, 0]
                )
            wrong = [
                [q.uid, "A" if q.code == "word" else "YES", 1, True, None] for q in qs
            ]
            for vals in routes.formats(qs, wrong).values():
                self.assertEqual(vals, [0, 0, 384, 0])
            for k in d.KINDS:
                self.assertEqual(counts[k], [192 * int(i == mode) for i in range(5)])


if __name__ == "__main__":
    unittest.main()
