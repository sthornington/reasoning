"""Test new paired prompts, the both-orders endpoint and actual worker ordering."""

import unittest
from unittest.mock import patch

import argument_switch as s


class Switch(unittest.TestCase):
    def test_equal_totals_can_keep_disjoint_successes(self):
        from argument_progress import common_pairs

        self.assertEqual(
            common_pairs({1, 2, 3}, {1, 4}, {2, 4}, {1, 2, 4}),
            [3, 1, 1, 0, 1, 0, 1, 1],
        )

    def test_reasoning_pair_losses(self):
        from argument_progress import changes, classify

        before = [
            {"uid": f"{i}-{j}", "pred": str(j), "correct": True, "done": True}
            for i in range(3)
            for j in range(2)
        ]
        after = [dict(v) for v in before]
        after[1].update(pred="0", correct=False)
        after[2].update(pred="", correct=False, done=False)
        after[3].update(pred="other", correct=False)
        self.assertEqual(
            changes(classify(before), classify(after)),
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        )
        self.assertRaises(ValueError, classify, after[:-1])
        self.assertRaises(ValueError, changes, classify(before), classify(after[2:]))
        after[1]["correct"] = True
        self.assertRaises(ValueError, classify, after)

    def setUp(self):
        self.catalog = {
            month: {
                "id": "test",
                "magnitude": 6.8 if int(month[-2:]) in s.book.LOW else 7.2,
            }
            for month in s.book.MONTHS.values()
        }

    def test_held_evidence(self):
        cases = s.panel()
        self.assertEqual(len(cases), 144)
        self.assertTrue(s.validate(cases, self.catalog))
        target = next(q for q in cases if q["condition"] == "distracted")
        target["q"] += "."
        self.assertRaises(ValueError, s.validate, cases, self.catalog)
        target["q"] = target["q"][:-1]
        target["observation"] = target["month"]
        self.assertRaises(ValueError, s.validate, cases, self.catalog)

    def test_perfect_and_one_bad_lookup(self):
        rows = []
        for q in s.panel():
            truth = s.g.e.target(q, self.catalog)
            answer = f"{truth} {q['card']} {self.catalog[q['month']]['magnitude']}"
            actions = [] if q["need"] == "read" else [["web", q["month"], 11]]
            rows.append(
                {"uid": q["uid"], "actions": actions + [["answer", answer, 10]]}
            )
        with patch.object(s, "read", return_value=self.catalog):
            self.assertTrue(
                all(
                    [len(x) for x in v] == [48, 24, 12]
                    for v in s.score(rows, "direct").values()
                )
            )
            idx = next(
                i for i, q in enumerate(s.panel()) if q["condition"] == "distracted"
            )
            rows[idx]["actions"][0][1] = s.panel()[idx]["observation"]
            result = s.score(rows, "direct")
            for task in ("first", "complete"):
                self.assertEqual(
                    list(map(len, result[task, "distracted"])), [47, 23, 11]
                )
                self.assertEqual(list(map(len, result[task, "clean"])), [48, 24, 12])
            self.assertRaises(ValueError, s.score, rows[::-1], "direct")

    def test_after_correct_lookup(self):
        from argument_progress import outcomes

        cases = [q for q in s.g.panel() if q["condition"] == "card"]
        records = []
        score = {"first": set(), "minimal": set(), "pairs": set()}
        for q in cases:
            item = q["name"], q["condition"], q["above"]
            verdict = s.g.e.target(q, self.catalog)
            score["first"].add(item)
            if q["above"]:
                score["minimal"].add(item)
            else:
                verdict = "NO" if verdict == "YES" else "YES"
            answer = f"{verdict} {q['card']} {self.catalog[q['month']]['magnitude']}"
            records.append(
                {
                    "uid": q["uid"],
                    "actions": [["web", q["month"], 8], ["answer", answer, 10]],
                }
            )
        self.assertEqual(
            outcomes(cases, records, score, self.catalog, "card"),
            [12, 12, 12, 0, 0, 12, 0, 0, 0],
        )
        ids = [i for i, q in enumerate(cases) if not q["above"]]
        for i, action in zip(
            ids[:3],
            (["answer", "YES 999 0.1", 10], ["web", "x", 7], ["cutoff", "", 24]),
            strict=True,
        ):
            records[i]["actions"][1] = action
        self.assertEqual(
            outcomes(cases, records, score, self.catalog, "card"),
            [12, 12, 12, 0, 1, 9, 1, 1, 0],
        )
        self.assertRaises(
            ValueError, outcomes, cases, records[::-1], score, self.catalog, "card"
        )

    def test_queue(self):
        import campaign

        jobs = list(campaign.plan())
        pos = {j.marker: i for i, j in enumerate(jobs)}
        selected = [s.reference()]
        for width in s.f.t.WIDTHS:
            for mode in s.g.t.MODE:
                selected.extend(s.jobs(width, mode))
        self.assertEqual(len(selected), 21)
        for job in selected:
            i = pos[job.marker]
            self.assertEqual(jobs[i], job)
            for dep in job.requires:
                self.assertLess(pos[dep], i)
