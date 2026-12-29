from types import SimpleNamespace
from unittest import TestCase

import rule_transfer_pairs as p


class Counterfactual(TestCase):
    def setUp(self):
        self.book = SimpleNamespace(TOPICS=["x"], MONTHS={"x": "m"})
        self.cat = {"m": {"magnitude": 8}}
        self.q = {
            "name": "x",
            "condition": "c",
            "above": True,
            "threshold": 7.2,
            "uid": "a",
            "need": "web",
            "month": "m",
            "card": "123",
        }
        self.web = ["web", "m", 5]
        self.facts = ["facts", "x", 5]
        self.good = ["answer", "YES 123 8", 9]

    def test_detours_and_grounded_errors(self):
        cut = ["cutoff", "", 768]
        invalid = ["invalid", "", 12]
        for turns, expected in [
            ([self.web, self.good], ("minimal", False, False, False)),
            ([self.facts, self.web, self.good], ("detour", False, False, False)),
            ([self.good], ("missing", False, False, False)),
            ([cut], ("missing", True, True, False)),
            ([self.web, cut], ("unfinished", True, False, False)),
            ([self.web, invalid], ("unfinished", False, False, True)),
            ([self.web, ["answer", "NO 123 8", 5]], ("judgment", False, False, False)),
            ([self.web, ["answer", "YES 432 8", 5]], ("citation", False, False, False)),
        ]:
            self.assertEqual(
                p.outcome(self.q, turns, self.book, self.cat, 768), expected
            )
        self.assertRaises(ValueError, p.outcome, self.q, [cut], self.book, self.cat, 24)

    def test_search_losses_separate_opening_from_later_steps(self):
        self.book.MONTHS["y"] = "z"
        histories = [
            [["cutoff", "", 768]],
            [["invalid", "", 10]],
            [self.good],
            [self.facts, self.good],
            [["web", "z", 3], self.good],
            [self.web, ["cutoff", "", 768]],
            [self.web, self.good],
        ]
        after = {
            i: p.route(self.q, turns, self.book, self.cat, 768)
            for i, turns in enumerate(histories)
        }
        self.assertEqual([v[1] for v in after.values()], [*p.FAILURES, "solved"])
        goal = dict.fromkeys(after, ("web", "solved"))
        before = {**goal, 6: ("web", "later")}
        self.assertEqual(
            p.changes(before, after, goal, "web"),
            [7, 6, 1, 1, 1, 6, 1, 1, 1, 1, 1, 1, 7, 1, 6],
        )
        after[0] = ("facts", "cutoff")
        self.assertRaises(ValueError, p.changes, before, after, goal, "web")

    def test_opposite_verdict_same_evidence_kept_separate_by_catalog(self):
        q2 = {**self.q, "uid": "b", "above": False}
        panel = ([self.q, q2], self.book, self.cat)
        first = {
            "rows": [
                {"uid": "a", "actions": [self.web, self.good]},
                {"uid": "b", "actions": [self.web, ["answer", "NO 123 8", 6]]},
            ]
        }
        second = {
            "rows": [first["rows"][0], {"uid": "b", "actions": [self.web, self.good]}]
        }
        data = {"first": first, "second": second}
        keys = {
            (part, ("x", "c", side))
            for part, side in [
                ("Search A", True),
                ("Search A", False),
                ("Search B", True),
            ]
        }
        expected = {"All searches": (4, keys), "All readings": (0, set())}

        def calculate():
            return p.audit(data, (panel, panel), 24, expected)

        counts, pairs = calculate()
        self.assertEqual(pairs["All searches"], {("Search A", "x", "c")})
        self.assertEqual(counts["All searches"]["judgment"], 1)
        q2["threshold"] = 7.3
        self.assertRaisesRegex(ValueError, "same evidence", calculate)
        q2["threshold"] = 7.2
        keys.clear()
        self.assertRaisesRegex(ValueError, "disagrees", calculate)
        q2["above"] = True
        self.assertRaisesRegex(ValueError, "Mismatched", calculate)

    def test_difference_of_effects_keeps_both_settings_in_the_same_topic(self):
        groups = [{1, 2, 3}, {4}, {5}, {6}]
        short = ({4}, {1, 2, 3, 4, 6})
        long = ({5}, {2, 4, 6})
        earlier, later, change = p.interaction(groups, short, long)
        self.assertEqual(earlier[:4], [4, 2, 0, 2])
        self.assertEqual(later[:4], [2, 3, 1, 0])
        self.assertEqual(change, [-2, 1, 2, 1, 0.75])
        self.assertRaises(ValueError, p.interaction, groups, short, ({7}, set()))
