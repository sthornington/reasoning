"""Controls for an exchange of two entries at unchanged marginal counts."""

import copy
import unittest
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import dense_probe_switch as s


class Switch(unittest.TestCase):
    def test_geometry(self):
        for seed in range(s.SEED, s.SEED + 24):
            qs = s.tasks(seed)
            self.assertEqual(len(qs), 48)
            self.assertEqual(len({q[1] for q in qs}), 48)
            for role, v, neg in product(s.ROLES, range(2), range(2)):
                self.assertEqual(
                    Counter(
                        t for (_, r, i, n), _, t in qs if (r, i, n) == (role, v, neg)
                    ),
                    dict.fromkeys("ABC", 2),
                )
            fixed = set()
            for goal, variants in s.groups(seed):
                fixed.add((goal, s.answer(variants[0, 0], 1 - goal)[0]))
                for neg in range(2):
                    a, b = variants[0, neg], variants[1, neg]
                    self.assertEqual(sum(x != y for x, y in zip(a, b, strict=True)), 2)
                    for old, new in zip(a, b, strict=True):
                        self.assertEqual(old[2:], new[2:])
                        self.assertEqual(old[1 - goal], new[1 - goal])
                    self.assertEqual(
                        Counter(x[:2] for x in a), Counter(x[:2] for x in b)
                    )
                    self.assertNotEqual(
                        s.p.solve(a, s.p.GOALS[goal])[0],
                        s.p.solve(b, s.p.GOALS[goal])[0],
                    )
                for v in range(2):
                    for old, new in zip(variants[v, 0], variants[v, 1], strict=True):
                        self.assertEqual((1 - old[0], 1 - old[1], *old[2:]), new)
            self.assertEqual(len(fixed), 6)

    def test_scoring(self):
        qs = s.tasks()
        ref = {k: a for k, _, a in qs}

        def score(pick):
            rows = [(pick(k, a), 2, True) for k, _, a in qs]
            return s.assess(qs, s.p.trial(rows, 1), 24)

        ok = score(lambda _k, a: a)
        self.assertEqual(len(ok["complete"]), 6)
        self.assertEqual(len(ok["both"]), 12)
        self.assertEqual(ok["changed"][s.MOVE], 12)
        self.assertEqual(ok["changed"][s.HOLD], 0)
        constant = score(lambda *_: "A")
        self.assertEqual(len(constant["hits"]), 16)
        self.assertEqual(len(constant["pairs"][s.MOVE]), 0)
        self.assertEqual(len(constant["pairs"][s.HOLD]), 4)
        ignore = score(lambda k, _: ref[k[0], k[1], 0, k[3]])
        self.assertEqual(len(ignore["hits"]), 36)
        self.assertEqual(len(ignore["both"]), 0)
        self.assertEqual(len(ignore["complete"]), 0)

    def test_timing_replay_and_corruption(self):
        qs = s.tasks()
        rec = s.p.trial(
            [("", 24, False), ("A.", 2, True)] + [(a, 1, True) for _, _, a in qs[2:]], 1
        )
        scores = s.assess(qs, rec, 24)
        self.assertEqual((scores["timeout"], scores["malformed"]), (1, 1))
        trials = {k: copy.deepcopy(rec) for k in s.e.ORDERS}
        data = {
            "trials": trials,
            "buffers": dict.fromkeys(("model", "adapter", "compute", "KV"), 1),
        }
        s.validate(s.p.u.D, data)
        trials["first"]["rows"][1][0] = "C"
        with self.assertRaises(ValueError):
            s.validate(s.p.u.D, data)
        bad = copy.deepcopy(rec)
        bad["rows"][0][0] = "A"
        with self.assertRaises(ValueError):
            s.assess(qs, bad, 24)
        with self.assertRaises(ValueError):
            s.assess(qs[:-1], rec, 24)
        with self.assertRaises(ValueError):
            s.assess(qs, rec, 2048)

    def test_teacher_and_prerequisites(self):
        qs = s.tasks()
        truth = {pair: target for _, pair, target in qs}
        calls = []

        class Teacher:
            def generate(self, batch, cap):
                calls.append((len(batch), cap, self.thinking))
                return [(truth[pair], 3, True) for pair in batch]

        data = s.teach({"batch": 24}, list(truth), Teacher())
        self.assertEqual(calls, [(24, 24, False)] * 2 + [(24, 2048, True)] * 2)
        results = s.validate(s.p.TEACHER, data)
        self.assertTrue(all(len(x["complete"]) == 6 for x in results.values()))
        wide, compact, teacher = s.jobs()
        for job in (wide, compact):
            self.assertIn(job.marker, teacher.requires)
        self.assertIn(s.limit.DONE, teacher.requires)
        for job, arm in zip(s.jobs(), s.p.ARMS, strict=True):
            self.assertEqual(job.command[-2:], ("dense_probe_switch.py", arm))

    def test_aggregate_and_teacher_losses(self):
        import dense_budget_report as report

        qs = s.tasks()
        exact = s.p.trial([(answer, 1, True) for _, _, answer in qs], 1)
        fixed = s.p.trial([("A", 1, True)] * len(qs), 1)

        def verified(arm):
            if arm == s.p.TEACHER:
                doc = {"trials": {"24": fixed, "2048": exact}}
            else:
                doc = {
                    "trials": dict.fromkeys(s.e.ORDERS, fixed),
                    "buffers": dict.fromkeys(("model", "adapter", "KV", "compute"), 1),
                }
            return {}, doc, s.validate(arm, doc)

        with (
            patch.object(s, "marker", return_value=Path(__file__)),
            patch.object(s, "checked", side_effect=verified),
        ):
            lines = report.switches()
        self.assertIn("| 120B 2048 | dual | hits | 48 | 16 | 32 | 0 |", lines)
        self.assertIn("| 120B 2048 | union | complete | 6 | 0 | 6 | 0 |", lines)
        for block in "\n".join(lines).split("\n\n"):
            if block.startswith("|"):
                self.assertEqual(len({r.count("|") for r in block.splitlines()}), 1)
