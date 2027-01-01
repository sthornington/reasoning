"""Isolate the smaller head and verify the counterfactual score bookkeeping."""

from unittest import TestCase

import dense_three_presence_report as r

x, e, p = r.x, r.e, r.probe
c = e.capture


class PresenceTests(TestCase):
    def test_split_transplants_are_disjoint(self):
        split = r.split
        raw = bytes(11280 + e.t.e.BYTES)
        trained = e.pack(raw, e.KEYS, [b"x" * (4 * e.W), b"y" * (4 * e.W)], [0] * 9)
        for arm, key in ((split.MONTH, 2), (split.VALUE, 4)):
            edited = split.transplant(raw, trained, arm)
            offset = e.offset(key)
            end = offset + 4 * e.W
            self.assertEqual(raw[:offset] + raw[end:], edited[:offset] + edited[end:])
            self.assertEqual(edited[offset:end], trained[offset:end])
            self.assertRaises(ValueError, split.transplant, edited, trained, arm)
        self.assertIs(split.stage().binary, x.prev.stage().binary)
        self.assertIs(
            split.sessions().Engine.generate.__globals__["b"].vector, split.path
        )
        self.assertEqual(len(list(split.jobs())), 9)
        self.assertEqual(split.path(split.BASE), split.path(split.RESET))

    def test_development_pairs(self):
        ids = c.indices()
        self.assertEqual(len(ids), 240)
        self.assertEqual(len(set(ids)), 240)
        self.assertLess(max(ids), c.d.N)
        for k in range(24):
            group = ids[k * 10 : (k + 1) * 10]
            self.assertEqual([j % 10 for j in group], list(range(10)))
            self.assertEqual({j // 40 for j in group}, {k})
            self.assertEqual(len({j // 10 for j in group}), 1)
        self.assertIs(c.stage().pairs.checked, c.training)
        self.assertEqual(c.stage().LAYERS, (0, 12))

    def test_two_scores_and_counterfactuals(self):
        import numpy as np

        x = np.array([[[2.0], [3.0], [8.0], [40.0]], [[1.0], [0.0], [7.0], [5.0]]])
        a, b = e.margins(x, np.array([3, 4]), np.ones(1))
        self.assertEqual(a.tolist(), [-5.0, 2.0])
        self.assertEqual(b.tolist(), [1, 2])
        matrix, n = e.readout(
            np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]]), np.array([0, 1, 2])
        )
        self.assertEqual(n, 3)
        data = [
            (-1, -1),
            (-1, -1),
            (-1, -1),
            (1, -1),
            (1, -1),
            (1, 1),
            (1, -1),
            (1, 1),
            (1, 1),
            (1, 1),
        ]
        labels = [0, 0, 0, 1, 1, 2, 1, 2, 2, 2]
        w = matrix.ravel()
        self.assertEqual(r.patch(w, data, labels, 1, 4), (1, 1, 0, 1))
        self.assertEqual(r.patch(w, data, labels, 4, 5), (1, 0, 1, 1))
        self.assertEqual(r.patch(w, data, labels, 1, 2), (1, 1, 1, 1))
        self.assertRaises(ValueError, r.patch, w, data[:9], labels, 1, 4)

    def test_physical_sizes(self):
        import struct

        body = bytearray(11280 + e.t.e.BYTES)
        _, offset, width = e.d.refit.boundaries(body)
        for i in range(4):
            struct.pack_into("<f", body, offset + i * width, i + 1)
        keys = [bytes([i]) * (4 * e.W) for i in (2, 4)]
        weights = list(range(1, 10))
        full = e.pack(body, e.VOTE, keys, weights)
        small = e.pack(body, e.SMALL, keys, weights)
        self.assertEqual(len(body) - len(small), e.SAVING)
        self.assertEqual(len(full) - len(small), 2 * width)
        self.assertEqual(struct.unpack_from("<f", small, offset)[0], 6)
        self.assertEqual(small[offset + width :], full[offset + 3 * width :])
        self.assertEqual(e.MATRIX.unpack(small[-36:]), tuple(weights))
        neg = e.pack(body, e.NEG, keys, weights)
        self.assertEqual(neg[:-36], full[:-36])
        self.assertEqual(e.MATRIX.unpack(neg[-36:]), (-1, -2, 3, -4, -5, 6, -7, -8, 9))
        self.assertEqual(e.path(e.RESET), e.path(e.BASE))

    def test_probes_and_duplicates(self):
        line = p.POINT.pack(2.0, -1.0, 1, 3, 2, 1, 57445)
        suffix = p.t.b.STATS.pack(1.0, 1200.0)
        seq = [[1, 2, 3, 4]]
        self.assertEqual(len(p.parse(line + line + suffix, seq, [0])), 1)
        other = p.POINT.pack(2.0, -1.0, 1, 3, 2, 1, 14089)
        invalid = p.POINT.pack(2.0, -1.0, 3, 3, 2, 1, 57445)
        self.assertRaises(ValueError, p.parse, line + other + suffix, seq, [0])
        self.assertRaises(ValueError, p.parse, invalid + suffix, seq, [])

    def test_dispatch_and_scope(self):
        self.assertIs(x.stage().inputs, x.prev.inputs)
        self.assertEqual(x.sessions().ORDER, e.ORDER)
        self.assertIs(x.sessions().Engine.generate.__globals__["b"].vector, e.path)
        jobs = [c.job(), e.job(), *p.jobs(), *x.jobs()]
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        self.assertNotIn(e.SMALL, x.prev.edit.ORDER)
        self.assertEqual(len(list(x.jobs())), 13)
        for mode in (x.t.MAIN, x.t.TOOLS):
            self.assertIn("if(mode==7) read_rows(f,compact)", x.program(mode))
            self.assertNotIn("queries.data()", x.program(mode))
        self.assertIn("bridge.margin(2)", p.program())
