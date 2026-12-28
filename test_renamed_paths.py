import unittest

import renamed_paths as r


class NewAssignments(unittest.TestCase):
    def test_sites_and_controls(self):
        effects = {
            f"blk.{i}.{kind}_norm.weight": i
            for kind in ("attn", "ffn")
            for i in range(26)
        }
        selected = r.choose(effects)
        self.assertEqual(len(set(selected["name-draw"])), 12)
        self.assertEqual(
            {int(k.split(".")[1]) for k in selected["name-chosen"]}, set(range(20, 26))
        )
        self.assertEqual(r.choose(effects), selected)
        self.assertRaises(ValueError, r.choose, {})
        self.assertEqual([len(r.probes(group)) for group in r.PANELS], [24, 24])
        for group in r.PANELS:
            trials = r.probes(group)
            for i in range(0, 24, 4):
                a, b, c, d = trials[i : i + 4]
                self.assertEqual(a["user"], b["user"])
                self.assertNotEqual(a["user"], c["user"])
                self.assertEqual(a["gold"], d["gold"])
                self.assertEqual(b["gold"], c["gold"])

    def test_matching_targets(self):
        rows = {q["uid"]: q for q in r.e.questions()}
        legal = list(range(11))
        paths = {}
        cat = {m: {"magnitude": 7.4, "id": "test"} for m in r.e.task.MONTHS.values()}
        for q in rows.values():
            trail = [[k, r.e.keys(q)[k], 4] for k in r.e.NEEDS[q["need"]]]
            trail.append(["answer", f"{r.e.target(q, cat)} {q['card']} 7.4", 6])
            paths[q["name"], q["above"], q["need"]] = q, trail
        batches = [
            r.practice(paths, r.dictionary(k, 0, legal), 2, [0, 3], True, cat)
            for k in r.FITS
        ]
        for b in batches:
            self.assertEqual(len(b), 12)
            for i in (0, 3, 6, 9):
                self.assertIn(b[i]["gold"].split()[1], b[i]["user"])
        for i in (1, 2, 4, 5, 7, 8, 10, 11):
            self.assertEqual(len({b[i]["gold"] for b in batches}), 1)
        self.assertEqual(len({b[0]["gold"] for b in batches}), 3)
        self.assertRaises(ValueError, r.book, ["A"] * 12)

    def test_queued_files(self):
        built, *tests = r.jobs()
        self.assertEqual(len(tests), len(r.FILES))
        self.assertTrue(all(built.marker in t.requires for t in tests))
        for k in r.FILES:
            self.assertEqual(r.path(k), r.e.rev.student_file(k))
        self.assertRaises(ValueError, r.path, "name-invalid")
