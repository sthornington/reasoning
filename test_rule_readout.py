import unittest

import numpy as np

import rule_people as m
import rule_people_trial as t
import rule_readout as p


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.options = [[0, 1, 2, 3], [1, 0, 2, 3]]

    def test_independent_role_and_answer(self):
        y = p.labels(self.options)
        np.testing.assert_array_equal(y[0, :24], y[1, :24])
        self.assertEqual(y[:, :12].sum(), 8)
        self.assertEqual(y[:, 24:].argmax(1).tolist(), [0, 1])
        self.assertEqual(y[0, 12:16].tolist(), [1, -1, 0, 0])
        with self.assertRaises(ValueError):
            p.labels([[0, 1, 2, 3], [1, 0, 4, 5]])

    def test_unselected_winner_and_distractors(self):
        people = p.labels(self.options)[:, :12]
        scores = p.labels(self.options)[:, 24:]
        scores[0, 4] = 2
        scores[1, 2] = 2
        ok = p.choose(scores, people, self.options)
        self.assertEqual(ok["two"], [True, True])
        self.assertEqual(ok["four"], [True, False])
        self.assertEqual(ok["twelve"], [False, False])
        self.assertEqual(ok["predicted"], ok["four"])
        people[0, 5] = 5
        people[0, 0] = 0
        self.assertEqual(
            p.choose(scores, people, self.options)["predicted"], [False, False]
        )

    def test_no_test_centering(self):
        x = np.array([[0.0, 1], [1, 0]])
        y = p.labels(self.options)
        a = p.regress(x, y, x[:1])
        b = p.regress(x, y, np.vstack((x, 100 * x)))
        for small, large in zip(a, b, strict=True):
            np.testing.assert_allclose(small[0], large[0])
        self.assertEqual(a[2][0].argmax(), 0)
        with self.assertRaises(ValueError):
            p.regress(x * 0, y, x)

    def test_selection_masks_and_panels(self):
        self.assertEqual(m.mask([2, 0, 1, 3]), 15)
        self.assertEqual(m.mask([0, 1, 3, 2]), 15)
        with self.assertRaises(ValueError):
            m.mask([0, 1, 1, 2])
        for panel, train in p.FOLDS.items():
            self.assertNotIn(panel, train)
            self.assertNotIn("Fifth", train)
            self.assertIn(m.DONE, t.job(panel).requires)
            self.assertIn(p.r.marker(panel), t.job(panel).requires)
        for name in t.ARMS[2:]:
            self.assertEqual(t.sources()[-1].count(f'select("{name}",'), 1)
        self.assertNotIn('sample("gate",', t.sources()[-1])
        self.assertIn("Rollback altered replies", t.sources()[-1])

    def test_custom_parser(self):
        batch = [([34], "Ava", 42)] * 24
        out = []
        for k in t.ARMS:
            if k == "after":
                out += ["WORK 0"] + ["limit 741 744"] * 24
            out += [k] + ["2 42 1 417661"] * 24
        raw = "\n".join([*out, "RESTORED"])
        record = t.r.parse(raw, batch, t.ARMS)
        self.assertEqual(set(record["results"]), set(t.ARMS))
        with self.assertRaises(ValueError):
            t.r.parse(raw, batch)
