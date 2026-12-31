import unittest

import dense_joint_memory_report as r

m = r.m


class Exchange(unittest.TestCase):
    def simulate(self, n=13):
        ids = [[2, 3, 34]] * n
        records = ["READY"]
        for _, block in m.batches(ids):
            for key in ("a", "b", *m.MODES):
                tag = -1 if len(key) == 1 else 6
                answer = {"www": "a", "ddd": "b"}.get(key, key)
                records.extend(
                    [f"FINAL closed 7 1 {tag} {answer.encode().hex()}"] * len(block)
                )
        records.append("VERIFIED")
        return ids, "\n".join(records)

    def test_replay(self):
        ids, text = self.simulate()
        rows = m.parse(text, ids, {(0, m.W): ["a", 7, True, "closed"]})
        self.assertEqual(len(rows), 13)
        self.assertEqual(rows[-1]["ddd"][0], "b")
        self.assertEqual(rows[0]["wkd"][0], "wkd")
        self.assertEqual(len(set(m.MODES)), 16)
        self.assertEqual(m.OWN, ("www", "ddd"))

    def test_changed_replay(self):
        ids, text = self.simulate()
        for old, new in [
            ("6 61", "6 62"),
            ("6 62", "6 61"),
            ("6 61", "5 61"),
            ("6 61", "7 61"),
            ("VERIFIED", "other"),
        ]:
            with self.assertRaises(ValueError):
                m.parse(text.replace(old, new, 1), ids, {})

    def test_reference(self):
        ids, text = self.simulate()
        with self.assertRaises(ValueError):
            m.parse(text, ids, {(0, m.D): ["a", 7, True, "closed"]})

    def test_block(self):
        ids = [[i, 34] for i in range(14)]
        lines = m.payload(ids).splitlines()
        self.assertEqual(lines[0], "0 12")
        self.assertEqual(lines[1:13], lines[13:25])
        self.assertEqual(lines[25], "12 2")
        self.assertEqual(lines[26:28], lines[28:30])

    def test_semantics(self):
        self.assertEqual(
            r.classify("AB", ["A B", 7, True, "closed", 4], True), (False, True)
        )
        self.assertEqual(
            r.classify("AB", ["ab", 7, True, "closed", 4], True), (False, False)
        )
        self.assertEqual(
            r.classify("AB", ["ab", 7, True, "closed", 4], False), (True, False)
        )
        self.assertEqual(
            r.classify("AB", ["AB", 8, False, "limit", 4], True), (False, False)
        )

    def test_paired(self):
        def row(*good):
            return {
                k: [("a" if k in good else "b"), 8, True, "closed", 5] for k in m.MODES
            }

        pairs = [("logic", str(i), "a", i != 1) for i in range(3) for _ in range(2)]
        rows = [
            row("ddd", "wdd"),
            row("ddd"),
            row("wdd"),
            row("wdd"),
            row("wdd", "ddw"),
            row("wdd", "ddw"),
        ]
        gold, v, _ = r.score(pairs, rows)
        self.assertEqual(gold["unaided"], {"0", "2"})
        self.assertEqual(v["wdd"]["logic"], {"1", "2"})
        self.assertEqual(r.direction(gold, v, "unaided"), [1, 1, 0, 1, 1, 1])
        with self.assertRaises(ValueError):
            r.score(pairs[:-1], rows[:-1])
        with self.assertRaises(ValueError):
            r.score(pairs, rows[:-1])
        rows[3].pop("wwd")
        with self.assertRaises(ValueError):
            r.score(pairs, rows)

    def test_jobs(self):
        jobs = list(m.jobs())
        self.assertEqual(len(jobs), 6)
        self.assertEqual(len({v.key for v in jobs}), 6)
        self.assertEqual(len({v.marker for v in jobs}), 6)
        for job in jobs[1:]:
            self.assertIn(m.BUILT, job.requires)
            self.assertIn("memory_watch.py", job.command)
            self.assertIn(".local/gpu.lock", job.command)
            for w in m.j.WIDTHS:
                self.assertIn(m.b.marker(w, m.j.JOINT), job.requires)
        for job in jobs[2:]:
            self.assertIn(m.marker(m.WIDE), job.requires)

    def test_interaction(self):
        solved = {k: ({1, 2, 3, 4} if k == "www" else {4}) for k in m.MODES}
        self.assertEqual(r.split_gap({1, 2, 3}, solved), (3, [(1, 0, 3)] * 3))
        solved = {k: ({1} if k[1] == "d" else set()) for k in m.MODES}
        self.assertEqual(
            r.split_gap({1}, solved), (-1, [(0, 0, 0), (-1, -1, -1), (0, 0, 0)])
        )

    def test_native(self):
        src = m.source()
        for v in (
            "work_only(src.second)",
            "exact_reply(y[i],models[writer]",
            "exact_reply(y[i],reference",
            "t+1<work[i].begin",
            "Unexpected row type",
            "Metadata changed",
            "llama_state_seq_set_data",
        ):
            self.assertIn(v, src)
        self.assertNotIn("ofstream", src)
        self.assertNotIn("finish_again(", src)
