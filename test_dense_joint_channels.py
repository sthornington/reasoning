import unittest
from itertools import chain
from unittest.mock import patch

import dense_channel_report as r

a, t, probe, stop, replay = r.a, r.t, r.probe, r.stop, r.replay


class Transfer(unittest.TestCase):
    def test_reorder(self):
        import numpy as np

        source = {}
        for i in a.cap.f.SITES:
            l, b = a.cap.p.f.names(i)
            source[l] = np.arange(4 * 8448).reshape(4, 8448)
            source[b] = np.ones((3072, 4))
        keep = [[1, 0] for _ in range(26)]
        keep[2] = [0, 32, 3]
        result = a.restrict(source, keep)
        l, b = a.cap.p.f.names(2)
        np.testing.assert_equal(result[l][:, 256:512], source[l][:, -256:])
        np.testing.assert_equal(result[l][:, 512:], source[l][:, 768:1024])
        self.assertIs(result[b], source[b])
        keep[22] = [2, 2]
        with self.assertRaises(ValueError):
            a.restrict(source, keep)

    def test_missing_response(self):
        import numpy as np

        x = np.array([3.0, 4.0, 0])
        goal = np.array([2.0, 4.0, -3.0, 8.0])
        z = np.ones((4, 3))
        start = z * 0.5
        q = a.correction(goal, start, z, x)
        diff = q[a.PLUS].astype(float) - start
        np.testing.assert_allclose((q[a.PLUS] - z) @ x, goal, atol=0.004)
        np.testing.assert_allclose(diff, start - q[a.MINUS], atol=0.001)
        np.testing.assert_allclose(diff @ [4, -3, 0], 0, atol=0.005)
        np.testing.assert_equal(diff[:, 2], 0)
        with self.assertRaises(ValueError):
            a.correction(goal, start, z, x * 0)

    def test_heldout(self):
        import numpy as np

        rng = np.random.default_rng(84)
        l, b = a.cap.p.f.names(2)
        hold = np.zeros((4, 12))
        start = np.ones((4, 12), dtype="<f2")
        source = {a.EARLY: {l: start}, a.HOLD: {l: hold, b: rng.normal(size=(15, 4))}}
        x = rng.normal(size=(6, 768, 12))
        x[1] += 1

        def run():
            rows = {a.START: {l: start[:, :6]}, a.HOLD: {l: hold[:, :6]}}
            with patch.object(
                a.packs.original.alloc.g.m, "columns", return_value=list(range(6))
            ):
                scores = a.fit(rows, source, [[], [], [1]], x)
            return rows[a.PLUS][l], scores

        base = run()
        x[:, 512:] *= rng.normal(size=x[:, 512:].shape)
        after = run()
        np.testing.assert_equal(base[0], after[0])
        self.assertNotEqual(base[1], after[1])

    def test_labels(self):
        self.assertEqual(
            probe.FILES,
            (a.EARLY, a.HOLD, a.START, a.BODY, a.PLUS, a.MINUS, a.e.HALF, a.BASE),
        )
        self.assertEqual(probe.ORDER[7:], probe.FILES[2:])
        self.assertEqual(len(probe.ORDER), len(set(probe.ORDER)))
        self.assertEqual(probe.GOALS, ("first", "later"))
        self.assertEqual(probe.CHECK, ("start", "body", "plus", "minus"))
        self.assertEqual(t.source(t.RELOAD), a.BASE)
        with self.assertRaises(ValueError):
            t.source(a.e.SOFT)
        with self.assertRaises(ValueError):
            a.key("x", a.BASE)

    def test_deps(self):
        jobs = list(chain(probe.jobs(), t.jobs(), stop.jobs()))
        self.assertEqual(len(jobs), 66)
        self.assertEqual(len({v.marker for v in jobs}), 66)
        self.assertEqual(len({v.key for v in jobs}), 66)
        for x in jobs:
            if x.marker not in (a.DONE, stop.BUILT):
                self.assertIn("memory_watch.py", x.command)
                self.assertIn(".local/gpu.lock", x.command)
            if x.key.startswith("channel-tools-") or x.key.startswith(
                "channel-reason-"
            ):
                w, m = x.command[-2:]
                self.assertIn(probe.marker(w), x.requires)
                if m == t.RELOAD:
                    self.assertTrue(
                        all(t.tool_marker(w, u) in x.requires for u in t.EDITS)
                    )
                if x.key.startswith("channel-reason-"):
                    self.assertIn(t.tool_marker(w, t.RELOAD), x.requires)
            if x.key.startswith("deadline-768"):
                self.assertTrue(
                    all(
                        stop.marker(k, *x.command[-2:]) in x.requires
                        for k in stop.BUDGETS[:-1]
                    )
                )

    def test_ratio(self):
        def item():
            return {
                "scores": {k: [0] * 10 for k in probe.ORDER},
                "movement": {k: (1 if k == "first" else 2) for k in probe.ORDER},
                "error": [[0.5, 1, 0, 1], [4, 1, 8, 3]],
            }

        rows = [item() for _ in range(probe.n.N)]
        with (
            patch.object(probe.n.p, "winner", return_value=0),
            patch.object(probe.n.p.g.tab, "labels", return_value=[None, [1] * 64]),
        ):
            self.assertEqual(
                probe.summary(rows)["relative"], [[0.5, 1, 0, 1], [2, 0.5, 4, 1.5]]
            )
            rows[0]["error"][0][2] = float("nan")
            with self.assertRaises(ValueError):
                probe.summary(rows)

    def test_losses(self):
        stats = r.outcome("play", {2, 4, 5}, {"play": {1, 2, 3, 4}}, {"play": {1, 2}})
        self.assertEqual(stats, [3, 2, 2, 1, 2, 1, 1, 1])
        with self.assertRaises(ValueError):
            r.table("A/B", ["| a | b | c |"], 1)

    def test_movement(self):
        self.assertEqual(r.geometry(1, 0), (1, 1))
        self.assertEqual(r.geometry(4, 1), (2, 1))
        self.assertEqual(r.geometry(1, 2), (1, 0))
        self.assertEqual(r.geometry(1, 4), (1, -1))
        for pair in ((1, 5), (0, 1), (1, -1), (float("nan"), 0)):
            with self.assertRaises(ValueError):
                r.geometry(*pair)


class Deadlines(unittest.TestCase):
    def test_game_decomposition(self):
        case = ("ABC", "213", "132")
        base = {"done": True, "moves": "AC", "correct": False}
        for reply, score in (
            ("B C A", "spaces"),
            ("A B C", "wrong"),
            ("B,C,A", "other"),
            ("bca", "other"),
            ("BCA", "exact"),
        ):
            v = {**base, "final": reply, "correct": score == "exact"}
            self.assertEqual(replay.game_stage(v, case), score)
        self.assertEqual(replay.game_stage({**base, "moves": "A"}, case), "one")
        self.assertEqual(replay.game_stage({**base, "moves": ""}, case), "zero")
        self.assertEqual(replay.game_stage({**base, "done": False}, case), "unfinished")
        with self.assertRaises(ValueError):
            replay.game_stage({**base, "final": "BCA"}, case)

    def test_ending_counts(self):
        entries = []
        calls = []
        solved = set()
        for domain in ("balance", "logic", "riddle", "rule", "grid", "order"):
            for i in range(16):
                key = f"{domain}-{i}"
                solved.add(key)
                for k in range(2):
                    entries.append({"domain": domain, "uid": f"{key}-{k}", "length": 5})
                    calls.append([5, "limit" if i > k else "closed"])
        docs = {"first": {"rows": entries, "calls": [[42, calls]]}}
        gold = {"unaided": solved}
        lines = replay.endings("w", "s", docs, gold, solved)
        self.assertEqual(
            lines[0], "| w | s | unaided | 18 | 174 | 0 | 96 | 6 | 6 | 84 |"
        )
        calls[0][0] = 6
        with self.assertRaises(ValueError):
            replay.endings("w", "s", docs, gold, solved)

    def sample(self):
        return {
            "rows": [
                {
                    "uid": f"{i}-{z}",
                    "domain": "logic",
                    "done": True,
                    "correct": i != 2 or z != 1,
                    "length": 30 * i + z,
                }
                for i in (1, 2, 3)
                for z in (0, 1)
            ]
        }

    def test_pairs(self):
        first, second = self.sample(), self.sample()
        second["rows"].reverse()
        second["rows"][-1]["length"] = 55
        groups = replay.paired([first, second])
        self.assertEqual(replay.budget(groups, 52)[:2], (set(), set()))
        self.assertEqual(replay.budget(groups, 60)[:2], ({"1"}, {"1"}))
        self.assertEqual(replay.budget(groups, 100)[:2], ({"1", "2", "3"}, {"1", "3"}))
        self.assertEqual(replay.budget(groups, 10)[2], 120)
        second["rows"].pop()
        with self.assertRaises(ValueError):
            replay.paired([first, second])

    def test_duplicates(self):
        doc = self.sample()
        doc["rows"][1] = doc["rows"][0]
        with self.assertRaises(ValueError):
            replay.paired([doc])
        doc = self.sample()
        doc["rows"][0]["done"] = False
        with self.assertRaises(ValueError):
            replay.paired([doc])

    def test_policy(self):
        self.assertEqual(stop.source(768), stop.p.CPP.read_text())
        for n in stop.BUDGETS:
            task = stop.runner(n)
            self.assertEqual(task.p.live.reserve.CAP, n - 27)
            self.assertEqual(task.p.b.live.BUDGET, n)
            self.assertIn(f"forced.begin=={n - 24}", stop.source(n))
            self.assertEqual(stop.p.live.BUDGET, 768)
            self.assertEqual(stop.p.live.reserve.CAP, 741)
            with self.assertRaises(ValueError):
                task.p.prediction(f"FINAL limit {n - 24} 1 -1 61")
            self.assertEqual(
                task.p.prediction(f"FINAL limit {n - 23} 1 -1 61")[0].text, "a"
            )
        with self.assertRaises(ValueError):
            stop.cap(24)

    def test_reply(self):
        for s in (
            "FINAL closed 129 1 -1 61",
            "FINAL closed 12 0 -1 61",
            "FINAL limit 12 0 -1 -",
            "FINAL closed 12 1 129 -",
        ):
            with self.assertRaises(ValueError):
                stop.response(s, 128)
        line = "FINAL closed 87 1 5 62"
        self.assertEqual(stop.response(line, 768), stop.p.prediction(line))

    def test_replay(self):
        def doc():
            return {
                m: {"rows": [{}], "games": [{}], "calls": [[1, [[3, "closed"]]]]}
                for m in stop.p.ORDERS
            }

        a, z = doc(), doc()
        z["mixed"]["calls"][0][0] = 9
        self.assertTrue(stop.compared(a, z))
        z["mixed"]["calls"][0][1][0][0] = 4
        self.assertFalse(stop.compared(a, z))
        self.assertFalse(stop.compared(a, {}))
