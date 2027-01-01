import unittest
from itertools import product
from types import SimpleNamespace

import numpy as np

import dense_three_readapt_report as r

f, c, t = r.fit, r.cap, r.study


class ReaderTransfer(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(431)
        self.keys = list(
            product(
                ("parcel", "route"),
                range(4),
                *(range(2) for _ in range(4)),
                ("word", "ab", "ba"),
            )
        )
        self.rng.shuffle(self.keys)
        self.votes = self.rng.choice([-1.0, 0.0, 1.0], size=len(self.keys))
        self.source = self.rng.normal(size=(4, len(self.keys), 5))

    def test_request_exchange(self):
        y = f.targets(self.keys, self.votes, self.source)
        np.testing.assert_array_equal(y[f.TRANSPORT], self.source)
        np.testing.assert_array_equal(
            y[f.TEACHER][0], f.old.targets(self.keys, self.votes)
        )
        swapped = y[f.SWAP]
        for i, k in enumerate(self.keys):
            j = self.keys.index((*k[:4], 1 - k[4], *k[5:]))
            np.testing.assert_array_equal(swapped[:, i], self.source[:, j])
        np.testing.assert_array_equal(
            f.targets(self.keys, self.votes, swapped)[f.SWAP], self.source
        )
        with self.assertRaises(ValueError):
            f.targets(self.keys, self.votes, self.source[:3])

    def test_ridge_recovers_linear_response(self):
        x = self.rng.normal(size=(4, len(self.keys), 18))
        g = np.eye(18)[:3]
        w = self.rng.normal(size=(18, 5))
        w[:3] = 0
        y = f.targets(self.keys, self.votes, x @ w)
        weights = f.solve(x, g, y)
        for v in weights.values():
            np.testing.assert_allclose(g @ v, 0, atol=1e-5)
        self.assertLess(
            np.linalg.norm(weights[f.TRANSPORT] - w), 0.002 * np.linalg.norm(w)
        )
        self.assertGreater(np.linalg.norm(weights[f.SWAP] - w), 0.5 * np.linalg.norm(w))
        self.assertEqual(weights[f.TRANSPORT].dtype, np.dtype("<f4"))
        with self.assertRaises(ValueError):
            f.solve(x[:2], g, y)

    def test_sign_and_output_partition(self):
        scores = {"answer": {1, 2, 5}, "invalid": {3, 6}, "sign": {2, 3, 4, 6}}
        self.assertEqual(r.breakdown(scores, {1, 2, 3, 4, 7}), [2, 1, 1, 1])

    def test_response_format_is_diagnostic_only(self):
        word = SimpleNamespace(code="word", answer="YES")
        letter = SimpleNamespace(code="ba", answer="B")
        qs = [word, letter, letter, word, letter, word, word]
        signs = ["YES", "B", "B", "YES", "B", "NO", "YES"]
        raw = [
            ([11, 2], " a "),
            ([12, 2], "NO"),
            ([13, 2], "YES"),
            ([2], ""),
            ([12], "NO"),
            ([11, 2], "A"),
            ([13, 2], "YES"),
        ]
        self.assertEqual(r.output_errors(qs, raw, signs), (3, 2, 1, 1))

    def test_one_physical_file_and_frozen_reference(self):
        expected = set()
        for j, cut in zip(c.jobs(), c.CUTS, strict=True):
            fit, one, two = t.jobs(cut)
            self.assertIn(j.marker, fit.requires)
            self.assertIn(fit.marker, one.requires)
            self.assertIn(one.marker, two.requires)
            self.assertEqual(f.head(cut, f.RESET), f.ORIGINAL)
            self.assertEqual(f.head(cut, f.BASE), f.ORIGINAL)
            self.assertEqual(
                t.stage(cut, t.PANELS[0]).gain.head(f.TEACHER), f.head(cut, f.TEACHER)
            )
            expected.update((j.marker, fit.marker, one.marker, two.marker))
        self.assertEqual(len(expected), 8)
        self.assertEqual(len(set(r.milestones())), 6)
        self.assertEqual(len({c.marker(k, p) for k in c.CUTS for p in c.PANELS}), 10)
