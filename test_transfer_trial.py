import json
import unittest

import transfer_trial as u


class TestNewBindings(unittest.TestCase):
    def setUp(self):
        self.cat = {
            m: {"id": "example", "magnitude": 6.9 if int(m[-2:]) in u.book.LOW else 7.2}
            for m in u.book.MONTHS.values()
        }

    def test_disjoint_sources(self):
        self.assertTrue(u.design(self.cat))
        self.assertFalse(set(u.book.TOPICS) & set(u.r.WORDS))
        for i, name in enumerate(u.book.TOPICS):
            hit = json.loads(u.book.transfer_card(name))
            self.assertEqual(hit, {"index": i, "text": u.book.CARDS[i]})
        self.assertRaises(ValueError, u.book.transfer_card, "UNKNOWN")
        for row in self.cat.values():
            row["magnitude"] = 7.2
        self.assertRaises(ValueError, u.design, self.cat)

    def test_complete_required_paths_and_paired_scoring(self):
        rows = []
        for q in u.panel():
            _, message = u.render(q, [], self.cat)
            self.assertEqual(q["card"] in message, q["need"] == "read")
            self.assertEqual(("USGS " + q["month"]) in message, q["need"] != "both")
            calls = [[k, u.e.keys(q)[k], 3] for k in u.e.NEEDS[q["need"]]]
            ans = (
                u.e.target(q, self.cat)
                + " "
                + q["card"]
                + " "
                + str(self.cat[q["month"]]["magnitude"])
            )
            rows.append({"uid": q["uid"], "actions": calls + [["answer", ans, 5]]})

        def scores():
            s = u.score(rows, "direct", self.cat)
            return [s["first"], len(s["tools"]), len(s["pairs"]), s["all"], s["read"]]

        self.assertEqual(scores(), [72, 72, 36, 12, 24])
        j = next(j for j, q in enumerate(u.panel()) if q["need"] == "catalog")
        # Retrieving an already visible observation can still ground an answer.
        rows[j]["actions"].insert(1, ["web", u.panel()[j]["month"], 2])
        self.assertEqual(scores(), [72, 71, 35, 11, 24])
        self.assertEqual(u.score(rows, "direct", self.cat)["grounded"], 72)
        rows[j]["actions"].pop(1)
        i = next(i for i, q in enumerate(u.panel()) if q["need"] == "both")
        rows[i]["actions"] = [["invalid", "", 2]]
        self.assertEqual(scores(), [71, 71, 35, 11, 24])
        rows[i]["uid"] = "unknown"
        self.assertRaises(ValueError, scores)

    def test_dependencies(self):
        jobs = list(u.jobs())
        self.assertEqual(len(jobs), len(u.FILES) + len(u.LONG) - 1)
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertRaises(ValueError, u.marker, "wrong", "direct")
