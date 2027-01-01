import array
import struct
import unittest

import dense_three_evidence_trial as t


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.size = t.time.f.LENGTH + 8 + 9 * 4 * t.WIDTH
        self.parent = bytearray(self.size)
        struct.pack_into("<i", self.parent, t.POLICY, 6)
        self.parent[t.SLICE] = b"\x36" * (t.SLICE.stop - t.SLICE.start)
        self.parent = bytes(self.parent)
        self.w = {
            m: array.array(
                "f", [i + 1.0] * (t.WIDTH + 1) + [-i - 2.0] * (t.WIDTH + 1)
            ).tobytes()
            for i, m in enumerate(t.axes.METHODS)
        }

    def test_size_header_and_removal(self):
        items = t.install(self.parent, self.w, t.SITES)
        for a, v in items.items():
            self.assertEqual(v[: t.POLICY], self.parent[: t.POLICY])
            if a in (t.FLOOR, t.FIRST):
                self.assertEqual(len(v), self.size)
                self.assertEqual(v[t.POLICY + 4 :], self.parent[t.POLICY + 4 :])
                self.assertEqual(
                    struct.unpack_from("<i", v, t.POLICY)[0], 8 if a == t.FLOOR else 9
                )
            else:
                self.assertEqual(len(v), self.size - 78832)
                end = self.size - (t.SLICE.stop - t.SLICE.start)
                self.assertEqual(struct.unpack_from("<i", v, t.POLICY), (7,))
                self.assertEqual(v[t.SLICE.start : end], self.parent[t.SLICE.stop :])
                self.assertEqual(struct.unpack_from("<ii", v, end), (11, 13))
                if a in t.axes.METHODS:
                    self.assertEqual(v[end + 8 :], self.w[a])
        with self.assertRaises(ValueError):
            t.install(self.parent, self.w, [13, 11])
        with self.assertRaises(ValueError):
            t.install(self.parent, {**self.w, t.LABEL: b"bad"}, t.SITES)

    def test_reversal_includes_intercept(self):
        items = t.install(self.parent, self.w, t.SITES)
        n = t.WIDTH + 1
        for k, a in enumerate((t.CARD, t.DATE)):
            v = array.array("f", items[a][-8 * n :])
            orig = array.array("f", self.w[t.LABEL])
            self.assertEqual(
                list(v), [(-x if j // n == k else x) for j, x in enumerate(orig)]
            )

    def test_first_agreement_implies_whole_reply(self):
        r = {a: [([1, 2], "A"), ([3, 2], "B")] for a in t.ORDER}
        r[t.LABEL][1] = ([10, 3, 2], "C")
        t.validate(r)
        r[t.CARD][1] = ([10, 4, 2], "D")
        with self.assertRaises(ValueError):
            t.validate(r)
        r[t.CARD][1] = ([4, 2], "D")
        r[t.RESET][0] = ([7, 2], "E")
        with self.assertRaises(ValueError):
            t.validate(r)

    def test_shared_reader(self):
        for k in t.runner.KINDS:
            code = t.runner.program(k)
            self.assertIn("head.evidence_seen==(card ? 0 : 1)", code)
            self.assertIn("if(timing==7 && j<3) queries[j].fill(0)", code)
            self.assertIn("if(K==25 && j<3 && (!initial || timing==7))", code)
            self.assertIn("slot=card.score<=0 ? 0 : (date.score<=0 ? 1 : 2)", code)
            self.assertIn("decision[24]<0.7f", code)
            self.assertIn("logits[token]+gain>logits[best]", code)
            self.assertNotIn("later.data()", code)
        for c in t.axes.CUTS:
            tasks = list(t.jobs(c))
            self.assertEqual(len(tasks), 22)
            self.assertEqual(tasks[9].marker, t.trial.marker(c))
            self.assertEqual(tasks[18].marker, t.sessions.engine.marker(c))
            self.assertIn(t.time.sessions.engine.marker(c), tasks[10].requires)
            self.assertIn(t.axes.marker(c), tasks[0].requires)
            self.assertEqual(t.sessions.COMPARE, t.ORDER)
            self.assertTrue(all(j.marker.is_relative_to(t.ROOT) for j in tasks))
            self.assertEqual(t.head(c, t.BASE), t.head(c, t.RESET))
