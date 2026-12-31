"""Ensure goal switching and echo ambiguity are real and scored independently."""

import random
import unittest

import dense_one_probe as p


class Probe(unittest.TestCase):
    def test_topology(self):
        for seed in range(100):
            for long in (False, True):
                rows = p.board(random.Random(seed), long)
                labels = [2 + p.LABELS.index(p.solve(rows, k)[0]) for k in p.GOALS]
                self.assertNotEqual(*labels)
                connected = {rows[0]}
                for _ in range(8):
                    connected |= {
                        r
                        for r in rows
                        if any(r[j] == s[j] for j in labels for s in connected)
                    }
                self.assertEqual(len(connected), 8 if long else 4)
        rows[0] = rows[1]
        with self.assertRaises(ValueError):
            p.solve(rows, "X")

    def test_paired_requests(self):
        tasks = list(p.tasks())
        self.assertEqual(len(tasks), 32)
        self.assertEqual(len({q for _, q, _ in tasks}), len(tasks))
        for i in range(0, 32, 8):
            for j in range(4):
                _, q, _ = tasks[i + j]
                _, z, _ = tasks[i + j + 4]
                self.assertEqual(q[1].replace("bit: X", "bit: Y"), z[1])
            self.assertNotEqual(tasks[i][2], tasks[i + 4][2])
        self.assertEqual(set(tasks), set(list(p.tasks(16))[:32]))

    def test_credit(self):
        qs = list(p.tasks())
        rows = [[q[-1], 5, True] for q in qs]
        stats, values, solved = p.score(qs, rows)
        self.assertEqual(
            (stats["both"], stats["qualified"], stats["tables"], len(solved)),
            (4, 8, 8, 8),
        )
        self.assertTrue(all(sorted(s) == [0, 0.5, 1] for s in values.values()))
        rows[0][0] = "AB"
        stats = p.score(qs, rows)[0]
        self.assertEqual(
            (stats["opening"], stats["both"], stats["qualified"]), (7, 3, 8)
        )
        for c in "01":
            bad = [[c * 4 if key[-1] != "open" else "A", 4, True] for key, _, _ in qs]
            stats = p.score(qs, bad)[0]
            self.assertEqual(
                (stats["ranked"], stats["qualified"], stats["blind"]), (8, 0, 0)
            )
            self.assertEqual(stats["ambiguous"], 0)
        with self.assertRaises(ValueError):
            p.score(qs, rows[1:])

    def test_orders(self):
        items = list(p.tasks())
        ideal = [[q[-1], 4, True] for q in items]
        data = {
            "trials": {k: p.trial(ideal, 2.0) for k in p.e.ORDERS},
            "buffers": dict.fromkeys(("model", "adapter", "KV", "compute"), 2),
        }
        cfg = {"budget": 24, "role": p.u.D}
        self.assertEqual(p.validate(cfg, data)[0]["qualified"], 8)
        data["trials"]["reverse"]["rows"][1][0] = ""
        with self.assertRaises(ValueError):
            p.validate(cfg, data)
        a, b, c = p.jobs()
        self.assertEqual(c.requires, (a.marker, b.marker))
        self.assertEqual(c.command[0], "./vllm-run")
