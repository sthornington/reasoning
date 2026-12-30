"""Check itemwise changes under the two independent scale and layout swaps."""

from types import SimpleNamespace
from unittest import TestCase

import dense_scale_report as report


class ScaleCross(TestCase):
    def test_common_preferences_distinguish_scale_from_group_changes(self):
        data = [
            ("no", "yes", "no", "yes"),
            ("yes", "yes", "no", "no"),
            ("yes", "no", "no", "yes"),
            ("both", "yes", "both", "yes"),
            ("yes", "yes", "yes", "yes"),
            ("no", "yes", "no", "one"),
        ]
        arms = [
            {("Search A" if i < 3 else "Search B", i): x for i, x in enumerate(col)}
            for col in zip(*data, strict=True)
        ]
        compare = report.paired_tools.common_preferences
        self.assertEqual(compare(*arms), [(3, 1, 1), (2, 0, 0)])
        arms[0].popitem()
        with self.assertRaises(ValueError):
            compare(*arms)

    def test_both_files_have_to_cite_both_sides(self):
        prefs = report.paired_tools.preferences
        a = dict(enumerate(["yes", "no", "no", "one", "both", "no", "yes"]))
        b = dict(enumerate(["no", "yes", "yes", "yes", "no", "neither", "yes"]))
        self.assertEqual(prefs(a, b), (5, 2, 1, 1, 1))
        with self.assertRaises(ValueError):
            prefs(a, {**b, 3: "invalid"})
        with self.assertRaises(ValueError):
            prefs(a, {**b, 8: "no"})

    def test_all_sixteen_patterns_with_teacher_filter(self):
        ref = set(range(16))
        arms = [{i for i in ref if i & mask} | {99} for mask in (1, 2, 4, 8)]
        self.assertEqual(
            report.crossed_counts(ref, *arms),
            (16, 1, 15, *(["+4 / −4"] * 4), 5, 5, 0),
        )

    def test_double_and_single_effects(self):
        self.assertEqual(
            report.crossed_counts(set("abc"), set("ab"), {"b"}, set(), set("ab")),
            (3, 0, 2, "+0 / −2", "+1 / −0", "+0 / −1", "+2 / −0", 2, 0, 3),
        )

    def test_swaps_are_by_source_even_if_runs_arrive_out_of_order(self):
        def case(hits):
            names = (*report.h.UNAIDED, "unaided", "evidence", "games")
            return {k: set(hits) if k in ("grid", "unaided") else set() for k in names}

        questions = [SimpleNamespace(uid=f"{i}-{s}") for i in range(112) for s in "ab"]
        panel = ((questions,),)
        gold = case(["1", "56"])
        trials = {
            "local": [("moved", None, gold), ("own", None, case(["56"]))],
            "conditional": [("own", None, case(["1"]))],
        }
        self.assertEqual(report.crossed_report(gold, trials, panel), [])
        trials["conditional"].append(("moved", None, case([])))
        lines = report.crossed_report(gold, trials, panel)
        self.assertIn(
            "| unaided | 2 | 0 | 2 | +1 / −0 | +1 / −0 | +0 / −1 | +0 / −1 | 0 | 0 | 0 |",
            lines,
        )
        self.assertEqual(sum(s.startswith("| unaided draw ") for s in lines), 2)
        questions[112] = questions[0]
        with self.assertRaises(ValueError):
            report.crossed_report(gold, trials, panel)
