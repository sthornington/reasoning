"""Check unmatched groups, baseline conditioning and loss accounting."""

import unittest
from types import SimpleNamespace

import writer_recovery as h


class Recovery(unittest.TestCase):
    def test_long_tool_checks(self):
        import campaign

        jobs = list(campaign.plan())
        keys = [job.key for job in jobs]
        swap = keys.index(h.e.y.job(24).key)
        second = keys.index(h.e.y.job(14).key)
        targets = h.e.files(24)
        for k in (h.e.w.pg.base(24), *targets["14B"][:2], *targets["8B"][:2]):
            key = "independent-deliberating-" + k
            self.assertEqual(keys.count(key), 1)
            pos = keys.index(key)
            self.assertLess(keys.index("independent-direct-" + k), pos)
            self.assertLess(swap, pos)
            self.assertLess(pos, second)

    def test_matched_skill(self):
        cells = [((1, 2), (3, 3)), ((0, 0), (1, 3)), ((2, 4), (1, 4)), ((1, 1), (0, 0))]
        n, count, diff = h.matched(cells)
        self.assertEqual((n, count), (2, 13))
        self.assertAlmostEqual(diff, (1.2 * 0.5 - 2 * 0.25) / 3.2)
        self.assertEqual(h.matched([((0, 0), (1, 1))]), (0, 0, None))
        self.assertRaises(ValueError, h.matched, [((2, 1), (0, 1))])

    def test_compare(self):
        def records(right):
            return {
                i: h.Pair("same", v, True, ("closed", "limit"))
                for i, v in enumerate(right)
            }

        a = records([0, 1, 2, 2, 0, 1, 2])
        b = records([0, 2, 0, 2, 2, 1, 0])
        c = records([1, 0, 2, 2, 2, 0, 1])
        teacher = set(range(6))
        one, zero, match, gain, loss, wiped = h.effects(teacher, {1, 2, 3}, a, b)
        self.assertEqual((one, zero, match), ((1, 2), (1, 2), (1, 4, 0)))
        self.assertEqual(gain, [2, 1, 2, 2])
        self.assertEqual(loss, [1, 1, 1, 1])
        self.assertEqual(wiped, 1)
        self.assertEqual(
            h.agreement(teacher, a, c, b),
            [[0, 2, 1, 0, 0, 1], [1, 2, 0, 0, 1, 1], [2, 2, 1, 1, 0, 0]],
        )

    def test_extract(self):
        qs = [
            SimpleNamespace(uid="set-" + str(i), domain="same", answer=str(i))
            for i in range(2)
        ]
        rows = [
            {"uid": q.uid, "correct": True, "pred": q.answer, "done": True, "length": 3}
            for q in qs
        ]
        data = {
            "rows": rows,
            "plan": {"role": "student"},
            "calls": [[1, [(3, "closed"), (3, "limit")]]],
        }
        self.assertEqual(
            h.extract(data, qs, {"set"})["set"],
            h.Pair("same", 2, True, ("closed", "limit")),
        )
        self.assertRaises(ValueError, h.extract, data, qs, set())
        self.assertRaises(ValueError, h.extract, data, qs[::-1], {"set"})
