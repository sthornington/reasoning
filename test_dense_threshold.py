from unittest import TestCase

import dense_threshold as t
import dense_threshold_report as report


class Threshold(TestCase):
    def test_matched_records_require_equal_threshold_and_opposite_targets(self):
        from types import SimpleNamespace

        book = SimpleNamespace(TOPICS=("a", "b"), thresholds={"a": 7.0, "b": 7.0})
        conditions = set(t.s.g.CONDITIONS) - {"reading"}
        high = {("a", c) for c in conditions}
        keys = high | {("b", c) for c in conditions}
        self.assertEqual(report.paired_records(book, keys, high, high), 0)
        self.assertEqual(report.paired_records(book, keys, high, keys), 5)
        with self.assertRaises(ValueError):
            report.paired_records(book, keys, keys, high)
        book.thresholds["a"] = 7.1
        with self.assertRaises(ValueError):
            report.paired_records(book, keys, high, keys)

    def test_minimum_tenth_and_equality(self):
        for value, prior, expected in (
            (7.0, 7.0, 7.1),
            (7.04, 6.8, 7.1),
            (7.04, 7.1, 7.0),
            (7.1, 7.2, 7.0),
        ):
            for above in (True, False):
                q = {
                    "name": "test",
                    "month": "m",
                    "q": f"Compare with {prior}?",
                    "threshold": prior,
                    "above": above,
                }
                catalog = {"m": {"magnitude": value}}
                new = t.flip(q, catalog)
                self.assertEqual(
                    new, {**q, "threshold": expected, "q": f"Compare with {expected}?"}
                )
                self.assertNotEqual(t.e.target(new, catalog), t.e.target(q, catalog))
                self.assertEqual(q["threshold"], prior)
                with self.assertRaises(ValueError):
                    t.flip({**q, "q": q["q"] * 2}, catalog)

    def test_reversed_wordings_do_not_count_as_a_pair(self):
        def sample(hits):
            search = {("a", "both", side) for side in hits}
            read = {("b", "reading", side) for side in (True, False)}
            return {
                "minimal": search,
                "reading": read,
                "pairs": {("a", "both")} if len(hits) == 2 else set(),
            }

        good = sample([True, False])
        other = sample([False])
        self.assertEqual(
            report.complete({"first": good, "second": good}),
            {("a", "both"), ("b", "reading")},
        )
        self.assertEqual(
            report.complete({"first": good, "second": other}), {("b", "reading")}
        )
        self.assertEqual(
            report.complete({"first": sample([True]), "second": other}),
            {("b", "reading")},
        )
        with self.assertRaises(ValueError):
            report.complete({"first": good})
        with self.assertRaises(ValueError):
            report.complete(
                {"first": good, "second": {**other, "pairs": good["pairs"]}}
            )

    def test_teacher_comparison_uses_case_identity(self):
        self.assertEqual(
            report.comparisons({1, 2, 5}, {2, 3, 4}, {1, 2, 3, 6}), (2, 2, 1, 1, 1)
        )

    def test_second_threshold_run_keeps_both_original_search_groups(self):
        from pathlib import Path
        from unittest.mock import patch

        file = Path(__file__)
        pools = {
            report.MAIN: {("a", 1)},
            report.OTHER: {("a", 2)},
            report.READ: {("a", 3)},
        }
        all_search = pools[report.MAIN] | pools[report.OTHER]
        with (
            patch.object(t.h, "marker", return_value=file),
            patch.object(t.s.b, "load"),
            patch.object(t, "ROLES", (t.SHORT, t.LONG)),
            patch.object(t, "original", return_value=(file, None, None)),
            patch.object(t, "marker", return_value=file),
            patch.object(t, "reference"),
            patch.object(t, "checked"),
            patch.object(report, "read", return_value={"data": {}}),
            patch.object(report, "complete", return_value=all_search),
            patch.object(report, "groups", return_value=(pools, set())),
            patch.object(report, "paired_records", return_value=1) as pairs,
            patch.object(report, "audit", return_value=[(0,) * 6] * 2) as audit,
        ):
            report.report()
        self.assertEqual([x.args[1] for x in pairs.call_args_list], [all_search] * 2)
        self.assertEqual([x.args[2] for x in audit.call_args_list], [all_search] * 2)

    def test_same_files_and_serial_restoration(self):
        jobs = list(t.jobs())
        self.assertEqual(len(jobs), 16)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for job in jobs[1:]:
            role = job.command[-1]
            self.assertEqual(t.marker(role), job.marker)
            original, model, adapter = t.original(role)
            self.assertIn(original, job.requires)
            self.assertIn(t.READY, job.requires)
            if role in t.s.TEACHERS:
                self.assertNotIn("flock", job.command)
                self.assertIsNone(model)
                continue
            self.assertEqual(job.command[0], "flock")
            self.assertIsNotNone(model)
            if role == t.WIDE:
                self.assertIsNotNone(adapter)
                continue
            k, arm = role.split("-")
            if arm in t.t.fit.ARMS:
                self.assertEqual(adapter, t.t.fit.path(k, arm))
            else:
                self.assertIsNone(adapter)
            if arm != t.h.START:
                self.assertIn(
                    t.marker(k + "-" + t.ARMS[t.ARMS.index(arm) - 1]), job.requires
                )
            if arm == t.t.RESET:
                self.assertEqual((model, adapter), t.original(k + "-" + t.h.START)[1:])
