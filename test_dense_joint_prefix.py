import unittest

import dense_joint_prefix_report as s

p = s.p


class Prefix(unittest.TestCase):
    def data(self):
        old = [
            {
                "www": ["B", 35, True, "closed", 22],
                "ddd": ["A", 45, True, "closed", 29],
                "wdd": ["B", 35, True, "closed", 22],
            }
            for _ in range(24)
        ]
        rows = [
            {
                k: ["A", 45, True, "closed", 0, 0 if k == "common" else 21, -1, -1]
                for k in p.ARMS
            }
            for _ in range(24)
        ]
        peer = p.rotate(list("ABCD" * 6))
        return rows, old, peer

    def test_control(self):
        rows, old, peer = self.data()
        self.assertEqual(peer, [*range(4, 24), *range(4)])
        p.validate(rows, 0, old, peer)
        with self.assertRaises(ValueError):
            p.rotate(["A"] * 24)

    def test_noop(self):
        rows, old, peer = self.data()
        rows[2]["common"][0] = "B"
        with self.assertRaises(ValueError):
            p.validate(rows, 0, old, peer)

    def test_positions(self):
        for pos in (0, 1, 7, 20):
            rows, old, peer = self.data()
            for m in ("one", "four", "sixteen", "first128"):
                rows[3][m] = ["B", 29, True, "closed", 1, 21, pos, pos]
            p.validate(rows, 0, old, peer)
            rows[3]["one"][-1] = 21
            with self.assertRaises(ValueError):
                p.validate(rows, 0, old, peer)

    def test_cap(self):
        rows, old, peer = self.data()
        rows[4]["one"] = ["B", 28, True, "closed", 2, 21, 3, 5]
        with self.assertRaises(ValueError):
            p.validate(rows, 0, old, peer)
        rows[4]["one"][4] = 1
        with self.assertRaises(ValueError):
            p.validate(rows, 0, old, peer)

    def test_decoding(self):
        rows, old, peer = self.data()
        buf = ["READY"]
        for _ in range(2):
            buf += ["FINAL closed 35 1 -1 42"] * 12 + ["FINAL closed 45 1 -1 41"] * 12
        buf.append("COMMON 0")
        for m in p.ARMS:
            for _ in range(24):
                buf.extend(
                    [
                        f"EDIT {0 if m == 'common' else 21} -1 -1",
                        "FINAL closed 45 1 0 41",
                    ]
                )
        buf.append("VERIFIED")
        self.assertEqual(p.decode("\n".join(buf), old, peer), (rows, 0))
        with self.assertRaises(ValueError):
            p.decode("\n".join(buf[:-1]), old, peer)

    def test_gain(self):
        rows, old, _ = self.data()
        targets = [("games", str(i), "B", True) for i in range(24)]
        for z in rows[:12]:
            z["four"] = ["B", 38, True, "closed", 2, 21, 0, 1]
        stats, n, ok = s.evaluate(targets, old, {"rows": rows})
        self.assertEqual(n, 24)
        self.assertEqual(stats["four"][:7], [12, 12, 12, 0, 12, 12, 24])
        self.assertEqual(ok, [False, True])
        for z in rows[:12]:
            z["other4"] = z["four"]
        self.assertEqual(s.evaluate(targets, old, {"rows": rows})[2], [False, False])

    def test_native(self):
        code = p.source()
        self.assertIn("z.path.begin()+x.last+1", code)
        self.assertIn("x.changed || exact_reply", code)
        self.assertIn("window=128", code)
        self.assertIn("lead(src.second)", code)
        self.assertIn("limits[]={" + ",".join(map(str, p.BUDGET.values())) + "}", code)

    def test_deps(self):
        build, first, second = list(p.jobs())
        self.assertIn(p.m.BUILT, build.requires)
        self.assertIn(first.marker, second.requires)
        for j in (first, second):
            self.assertIn("memory_watch.py", j.command)
            self.assertIn(p.BUILT, j.requires)
            self.assertIn(p.m.marker(j.command[-1]), j.requires)
