from unittest import TestCase
from unittest.mock import patch

import rule_transfer_stop as s


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.batches = []

    def tokens(self, system, q):
        assert system == "rules advice"
        return [1, 17, 21, 34, 35, 6566, 1058]

    def request(self, url, body, **kwargs):
        if url == "/detokenize":
            return {"content": "reply"}
        assert url == "/completion"
        self.batches.append((body["prompt"], body["n_predict"]))
        result = []
        for i in range(len(body["prompt"])):
            tokens = next(self.replies)
            assert len(tokens) <= body["n_predict"]
            result.append(
                {
                    "stop_type": "eos" if tokens[-1] == 2 else "limit",
                    "tokens": tokens,
                    "index": i,
                    "truncated": False,
                    "tokens_predicted": len(tokens),
                }
            )
        return result


class Stop(TestCase):
    def check(self, policy, replies, want):
        client = FakeClient(replies)
        with (
            patch.object(s.e.pr, "cached", return_value={"direct": {}, s.MODE: {}}),
            patch.object(s.e, "guidance", return_value=" advice"),
        ):
            student = s.Student(client, s.MODE, 4, policy=policy)
            self.assertEqual(student.generate([("rules", "case")], 768), [want])
            self.assertEqual(student.engine.calls[0][:2], [1, want[1]])
        return [(r[0], n) for r, n in client.batches]

    def test_immediate_closes_field_without_work(self):
        batches = self.check("immediate", [[93, 2]], ("reply", 2, True))
        self.assertEqual(batches, [([1, 17, 21, 34, *s.reserve.END], 24)])

    def test_reserve_charges_boundary_and_stop_within_limit(self):
        work = [54] * 741
        batches = self.check("reserve", [work, [93] * 23 + [2]], ("reply", 768, True))
        self.assertEqual(
            batches,
            [([1, 17, 21, 34], 741), ([1, 17, 21, 34, *work, *s.reserve.END], 24)],
        )
        self.check("reserve", [work, [93] * 24], ("", 768, False))
        self.check("reserve", [[52, 2], [43, 2]], ("reply", 7, True))

    def test_closed_reply_not_replaced(self):
        self.assertEqual(
            len(self.check("reserve", [[52, 35, 87, 2]], ("reply", 4, True))), 1
        )
        self.assertEqual(
            self.check("reserve", [[52] * 740 + [35], [65, 2]], ("reply", 743, True))[
                -1
            ][1],
            27,
        )

    def test_schedule_partitions_only_teacher_successes(self):
        original = {0, 1, 2, 3, 9}
        immediate = {0, 1, 4, 5, 9}
        reserve = {0, 2, 4, 6, 9}
        self.assertEqual(
            s.by_schedule(set(range(8)), original, immediate, reserve), [1] * 8
        )
        for k in range(8):
            counts = s.by_schedule({k}, original, immediate, reserve)
            self.assertEqual(sum(counts), 1)
            self.assertEqual(counts[k], 1)

    def test_registry(self):
        jobs = list(s.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 8)
        for job in jobs:
            self.assertIn(s.w.marker("during"), job.requires)
        for arm in s.ARMS:
            self.assertIn(s.marker(arm, "immediate"), s.job(arm, "reserve").requires)
        for policy in s.POLICIES:
            baseline, edit = s.EXTRA
            self.assertIn(s.marker(baseline, policy), s.job(edit, policy).requires)
            self.assertIn(s.parent(edit), s.job(edit, policy).requires)
        self.assertRaises(ValueError, s.job, "teacher", "immediate")
        self.assertRaises(ValueError, s.job, "during", "unknown")

    def test_report_keeps_teacher_pair_ids_after_tool_counts(self):
        from types import SimpleNamespace

        import rule_joint_report as report
        import rule_transfer_pairs as pairs

        data = {"first": {"seconds": 1}, "second": {"seconds": 1}, "buffers": {"m": 1}}
        present = SimpleNamespace(exists=lambda: True)
        counts = {k: {"minimal": 1, "cutoff": 0} for k in pairs.FIELDS}
        solved = {k: {7} for k in pairs.FIELDS}
        with (
            patch.object(s, "ARMS", s.EXTRA),
            patch.object(s, "jobs", return_value=[SimpleNamespace(marker=present)]),
            patch.object(s, "parent", return_value=present),
            patch.object(s, "marker", return_value=present),
            patch.object(s, "read", return_value={"data": data}),
            patch.object(s, "reference"),
            patch.object(s, "checked", return_value=({}, data)),
            patch.object(s.w, "direct"),
            patch.object(s.w.work, "target"),
            patch.object(report, "categories"),
            patch.object(pairs.errors, "panels"),
            patch.object(pairs, "teacher"),
            patch.object(pairs, "audit", return_value=(counts, solved)),
            patch.object(
                pairs,
                "routes",
                return_value={
                    ("A", ("x", "c", True)): ("facts", "solved"),
                    ("A", ("y", "c", True)): ("web", "later"),
                },
            ),
        ):
            rows = s.report()
        self.assertTrue(
            any(
                f"| {s.EXTRA[1]} | immediate | All searches | 1 | 0 | 1 | 0 | 0 | 1 | 0 |"
                in line
                for line in rows
            )
        )
        self.assertTrue(
            any(
                f"| {s.EXTRA[0]} | immediate | {s.EXTRA[1]} | immediate | facts |"
                in line
                for line in rows
            )
        )

    def test_search_intersection_keeps_case_identity(self):
        routes = {}
        modes = ("direct", "immediate", "original")
        for arm, passes in zip(
            s.EXTRA, (({0, 1}, {1, 2}, {0, 1}), ({0, 1, 2}, {0}, {1, 2})), strict=True
        ):
            for mode, success in zip(modes, passes, strict=True):
                routes[arm, mode] = {
                    ("A", (f"q{i}", "c", True)): (
                        "facts",
                        "solved" if i in success else "later",
                    )
                    for i in range(3)
                }
        rows = s.stability(routes)
        self.assertIn(f"| {s.EXTRA[0]} | 3 | 2 | 2 | 2 | 3 | 1 |", rows)
        self.assertIn(f"| {s.EXTRA[1]} | 3 | 3 | 1 | 2 | 3 | 0 |", rows)
        self.assertTrue(any("| direct | immediate | 1 | -1 | -2 |" in r for r in rows))
        routes[s.EXTRA[1], "direct"].clear()
        self.assertRaises(ValueError, s.stability, routes)
