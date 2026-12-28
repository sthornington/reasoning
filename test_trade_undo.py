"""Check isolation, reversal and counting repeated web tool calls."""

import unittest

import trade_actions as a
import trade_undo as u


class Trace(unittest.TestCase):
    def test_net(self):
        old = [[1, 2, 4], [1, 4]]
        new = [[0, 3, 4], [3, 4]]
        moves = u.changes(old, new)
        self.assertEqual(moves, [[0, 0, 1], [0, 3, 2], [1, 3, 1]])
        result = old
        for m in moves:
            result = u.move(result, m)
        self.assertEqual(new, result)
        for m in moves:
            result = u.move(result, m, True)
        self.assertEqual(old, result)
        self.assertEqual(u.selected(new, moves, None), new)

    def test_order(self):
        trace = {"local": [0] * 72, "final": [4] * 72, "moves": []}
        self.assertEqual(u.choose(trace), [None, None])
        trace["moves"].append({"alone": [1] * 72, "undone": [5] * 72})
        self.assertEqual(u.choose(trace), [0, None])
        trace["moves"].append({"alone": [2] * 48 + [8] * 24, "undone": [0] * 72})
        trace["moves"].append({"alone": [-4] * 72, "undone": [8] * 72})
        self.assertEqual(u.choose(trace), [1, 0])
        self.assertEqual(u.attribution(trace)[1], [3, 2, 2, 2, 8, 6, 4, 4, 4, 4, 0])

    def test_actions(self):
        qs = [
            {"uid": i, "need": k, "month": "a"}
            for i, k in enumerate(("read", "web", "web"))
        ]
        rows = [
            {"uid": 0, "actions": [["answer", "ok", 6]]},
            {"uid": 1, "actions": [["web", "a", 6], ["web", "a", 8], ["web", "b", 8]]},
            {
                "uid": 2,
                "actions": [["web", "b", 6], ["web", "a", 8], ["answer", "ok", 9]],
            },
        ]
        self.assertEqual(a.decisions(qs, rows), [3, 1, 2, 0, 1, 1, 1])
        self.assertRaises(ValueError, a.decisions, qs, rows[::-1])

    def test_openings(self):
        names = ("cutoff", "facts", "cutoff", "invalid", "web", "invalid", "invalid")
        rows = [{"actions": [[name], ["facts"]]} for name in names]
        self.assertEqual(a.opening_counts(rows), [1, 3, 2])
        self.assertRaises(ValueError, a.opening_counts, [{"actions": [["other"]]}])

    def test_graph(self):
        import campaign
        import work_repeat as r

        plan = list(campaign.plan())
        pos = {w.marker: i for i, w in enumerate(plan)}
        self.assertEqual(len(pos), len(plan))
        for teacher in u.ARMS:
            task = u.job(teacher)
            i = pos[task.marker]
            self.assertEqual(plan[i], task)
            self.assertLess(pos[u.z.marker(u.N, teacher)], i)
            for k in u.keys(teacher):
                self.assertEqual(u.t.receipt(k), task.marker)
                self.assertLess(i, pos[r.z.marker(k)])
                self.assertLess(pos[r.z.marker(k)], pos[r.marker(k)])
                for bench in (a.g, a.f):
                    self.assertLess(i, pos[bench.marker(k, "direct")])
