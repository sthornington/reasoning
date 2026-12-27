"""Independent checks on the synthetic two-tool training and test split."""

import re
import unittest

from dispatch_study import COUNTS, examples, outcomes, protocol
from research_mcp import MONTHS, TOPICS


class DispatchTests(unittest.TestCase):
    def test_disjoint_records_and_toggled_conclusions(self):
        names = set(TOPICS)
        months = set(MONTHS.values())
        for tag, n in COUNTS.items():
            qs = examples(tag)
            self.assertEqual(len(qs), n * 8)
            self.assertEqual(len({q.user for q in qs}), n * 8)
            for j in range(0, len(qs), 8):
                group = qs[j : j + 8]
                name = group[0].gold.split()[1]
                month = group[1].gold.split()[1]
                self.assertNotIn(name, names)
                self.assertNotIn(month, months)
                names.add(name)
                months.add(month)
                self.assertIn(name, group[0].user)
                self.assertNotIn(month, group[0].user)
                self.assertIn(month, group[1].user)
                self.assertEqual(group[0].gold, group[4].gold)
                self.assertEqual(group[1].gold, group[5].gold)
                for q in (group[2], group[3], group[6], group[7]):
                    ask, card, measurement, _ = q.user.splitlines()
                    vote, code, value = q.gold.split()
                    self.assertIn(code, card)
                    self.assertIn(value, measurement)
                    threshold = float(re.findall(r"\d+\.\d", ask)[0])
                    self.assertEqual(
                        vote == "YES",
                        (float(value) >= threshold) == ("at least" in ask),
                    )
                self.assertNotEqual(group[2].gold.split()[0], group[3].gold.split()[0])

    def test_guesses_do_not_get_tool_credit(self):
        tag = "test"
        data = {
            "protocol": protocol(tag),
            "rows": [
                {"uid": q.uid, "done": True, "text": q.gold} for q in examples(tag)
            ],
        }
        self.assertEqual([sum(x.values()) for x in outcomes(data, tag)], [48] * 4)
        data["rows"][4]["text"] = "NO"
        data["rows"][21]["done"] = False
        self.assertEqual(
            [sum(x.values()) for x in outcomes(data, tag)], [47, 47, 48, 46]
        )
        data["rows"].reverse()
        with self.assertRaises(ValueError):
            outcomes(data, tag)
