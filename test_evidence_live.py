"""Require correct, minimal, counterfactual tool use under both inequalities."""

import unittest
from unittest.mock import patch

import evidence_live as e


class AutonomousEvidence(unittest.TestCase):
    def test_wins_require_both_conditions(self):
        cases, rows = [], []
        name = e.Directory.TOPICS[0]
        month = e.Directory.MONTHS[name]
        cat = {month: {"magnitude": 7.3}}
        for above in (True, False):
            for need in ("web", "read"):
                uid = str(len(cases))
                cases.append(
                    {
                        "uid": uid,
                        "month": month,
                        "name": name,
                        "need": need,
                        "above": above,
                        "card": "348",
                        "threshold": 7.2,
                    }
                )
                result = ("YES" if above else "NO") + " 348 7.3"
                calls = [["web", month, 3]] if need == "web" else []
                rows.append({"uid": uid, "actions": [*calls, ["answer", result, 5]]})
        with (
            patch.object(e, "read", return_value=cat),
            patch.object(e, "panel", return_value=cases),
        ):
            ok = e.score(rows, "direct")
            self.assertEqual(ok["whole"], {name})
            self.assertEqual(len(ok["both"]), 2)
            rows[1]["actions"].insert(0, ["web", month, 4])
            changed = e.score(rows, "direct")
            self.assertEqual(len(changed["both"]), 1)
            self.assertFalse(changed["whole"])
            self.assertEqual(len(changed["lookup"]), 2)
            rows[2]["actions"] = rows[2]["actions"][1:]
            self.assertFalse(e.score(rows, "direct")["both"])
            self.assertRaises(ValueError, e.score, rows[:-1], "direct")

    def test_launch_order(self):
        import campaign

        plan = list(campaign.plan())
        place = {v.key: i for i, v in enumerate(plan)}
        self.assertEqual(len(place), len(plan))
        for k in e.FILES[1:]:
            direct = plan[place[f"evidence-live-direct-{k}"]]
            long = plan[place[f"evidence-live-deliberating-{k}"]]
            self.assertIn(direct.marker, long.requires)
            self.assertIn(e.s.t.receipt(k), direct.requires)
            self.assertLess(place["evidence-live-teacher"], place[direct.key])
            self.assertLess(place[direct.key], place[long.key])
