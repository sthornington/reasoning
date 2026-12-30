import unittest

import rule_vote_normal as n


class Exchange(unittest.TestCase):
    def test_pairing(self):
        cases = n.h.u.cases()
        for i, (_, g) in enumerate(cases):
            j = n.donor(i)
            self.assertEqual(i // 12, j // 12)
            self.assertEqual(i % 4, j % 4)
            self.assertEqual(g[1], cases[j][1][1])
            self.assertNotEqual(g[2], cases[j][1][2])
            self.assertEqual(g[0] == cases[j][1][0], i % 12 // 4 == 1)

    def test_split(self):
        w, r = n.axes([1, 2.0, 4])
        a = [-2, 2, 3]
        b = [4, 5, 6]
        full, normal, complement, control = n.split(a, b, w, r)
        self.assertEqual(b, full)
        self.assertAlmostEqual(n.dot(normal, w), n.dot(b, w))
        self.assertAlmostEqual(n.dot(complement, w), n.dot(a, w))
        self.assertAlmostEqual(n.dot(control, w), n.dot(a, w))

        def sq(x):
            return sum((p - q) ** 2 for p, q in zip(x, a, strict=True))

        self.assertAlmostEqual(sq(normal), sq(control))
        self.assertAlmostEqual(sq(normal) + sq(complement), sq(b))

    def test_donor_movement(self):
        labels = [n.v.YES if g[0] == "YES" else n.v.NO for _, g in n.h.u.cases()]
        original = [[x, 0.0] for x in labels]
        swap = [
            [labels[n.donor(i)], 1 if labels[n.donor(i)] == n.v.YES else -1]
            for i in range(864)
        ]
        self.assertEqual(
            n.comparisons(labels, original, swap),
            [
                ["opposite", 576, 576, 0, 0, 576, 576, 576, 1.0],
                ["same", 288, 288, 288, 0, 0, 288, 0, 1.0],
            ],
        )
