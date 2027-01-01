"""Validate separation, replacement dimensions, scoring and decoder isolation."""

import unittest

import dense_three_span_report as r

x, d, e = r.x, r.d, r.e


class SpanTests(unittest.TestCase):
    def test_held_subjects_and_commands(self):
        names = ["Region" + str(i) for i in range(36)]
        qs = list(d.examples(names))
        self.assertEqual(len(qs), 1920)
        self.assertEqual({q["index"] for q in qs[:960]}, set(range(24)))
        for i in range(2):
            block = qs[960 + i * 480 : 1440 + i * 480]
            self.assertEqual({q["index"] for q in block}, set(range(24, 36)))
            self.assertEqual(
                r.counts(set(range(480)), block), [480, 144, 48, 48, 48, 144, 192, 48]
            )
            self.assertEqual(r.counts(set(range(480)) - {5}, block)[-1], 47)
            self.assertEqual(r.counts(set(range(480)) - {5, 25}, block)[-1], 47)
            self.assertEqual(r.counts(set(range(480)) - {5, 45}, block)[-1], 46)
            self.assertTrue(
                all("gold" not in one for one in r.reference.prompts(block))
            )
        self.assertEqual(
            [q["gold"] for q in qs[960:1440]], [q["gold"] for q in qs[1440:]]
        )

    def test_same_reply_only_if_ended(self):
        qs = [{"gold": "YES"}] * 3
        self.assertEqual(
            r.success([(" YES ", True), ("YES", False), ("NO", True)], qs), {0}
        )
        self.assertRaises(ValueError, r.success, [], qs)

    def test_second_and_third_argument_tokens(self):
        self.assertEqual(
            [e.slot("FACT", k, "body") for k in range(1, 5)], [3, 4, 14, 18]
        )
        self.assertEqual(e.slot("FACT", 3, "end"), 22)
        self.assertEqual(
            [e.slot(k, n, "body") for k, n in (("WEB", 2), ("YES", 1), ("NO", 5))],
            [6] * 3,
        )
        self.assertRaises(ValueError, e.slot, "FACT", 5, "body")
        a = [[7, 8, 9, 2], [7, 8, 9, 2], [7, 8, 9, 10, 2], [7, 8, 3, 10, 2]]
        y = [[7, 8, 9, 2], [7, 8, 9, 10, 2], [7, 8, 9, 10, 2], [7, 8, 9, 10, 11, 2]]
        self.assertEqual(
            r.audit.totals(a, y),
            [[1, 1, 1, 1, 0, 0], [2, 2, 2, 1, 1, 1], [1, 1, 0, 0, 0, 0]],
        )

    def test_same_size_and_unchanged_copy_keys(self):
        parent = bytes(11280 + d.e.BYTES)
        _, start, stride = d.refit.boundaries(parent)
        a = b"a" * 3 * stride
        b = b"b" * 20 * stride
        mixed = e.pack(parent, e.BOTH, a, b)
        self.assertEqual(len(parent), len(mixed))
        self.assertEqual(mixed[start : -2 * stride], a + b)
        self.assertEqual(parent[-2 * stride :], mixed[-2 * stride :])
        self.assertEqual(e.pack(parent, e.BASE, a, b)[start:], parent[start:])
        self.assertEqual(e.path(e.BASE), e.path(e.RESET))

    def test_private_stages_keep_correct_inputs(self):
        self.assertIs(d.r.stage().inputs, d.t.inputs)
        self.assertIs(x.stage().inputs, x.inputs)
        self.assertIs(x.sessions().Engine.generate.__globals__["b"].vector, e.path)
        self.assertEqual(x.sessions().ORDER, e.ORDER)
        self.assertEqual(x.sessions().ROOT, x.SESSIONS)
        self.assertEqual(e.capture.stage().checked.__defaults__, (e.capture.READY,))
        for mode in (x.t.MAIN, x.t.TOOLS):
            text = x.program(mode)
            self.assertIn("mode==4 && slot==18", text)
            self.assertIn("mode>=3 && decision[24]", text)
            self.assertEqual(text.count("bridge.choose(p,best)"), 1)
