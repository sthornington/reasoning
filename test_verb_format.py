"""Exercise matched opening decisions with synthetic observations only."""

import unittest
from unittest.mock import patch

import campaign
import verb_format as v
import verb_format_report as r


class VerbFormat(unittest.TestCase):
    def setUp(self):
        self.book = v.t.b.Book(
            {
                "seed": 43,
                "observations": {
                    k: {
                        "id": f"s{i}",
                        "month": k,
                        "as_of": "fake",
                        "url": "https://earthquake.usgs.gov/test",
                        "magnitude": 6.5 + i / 10,
                    }
                    for i, k in enumerate(v.t.b.DATES)
                },
            }
        )
        self.cases = v.t.panel(self.book, "first")
        mock = patch.object(
            v, "sources", return_value=(self.book, self.book.catalog, self.cases)
        )
        mock.start()
        self.addCleanup(mock.stop)

    def test_controls_match_canonical_prompts(self):
        for form in ("first", "second"):
            reference = {
                q["uid"]: v.g.h.x.render(q, [], self.book.catalog, self.book)
                for q in v.t.panel(self.book, form)
            }
            items = v.items("season", "base")
            self.assertEqual(len(items), 288)
            for key, q, p in items:
                if key[-1] == form:
                    self.assertEqual(p, reference[q["uid"]])
        for q in self.cases:
            if q["condition"] not in v.STATES:
                continue
            orig = q["others"]
            bigger = v.edit(q, self.book, "lesson", "third")["others"]
            self.assertEqual(bigger[:2], orig)
            self.assertNotIn(bigger[2], orig + [q["name"]])
            self.assertEqual(
                v.edit(q, self.book, "first", "reverse")["others"], orig[::-1]
            )

    def test_exact_opening_and_correct_target_are_separate(self):
        cases = v.items("season", "base")
        records, scores = [], []
        for key, q, _ in cases:
            need = v.e.NEEDS[q["need"]]
            if not need:
                cat = self.book.catalog
                action = (
                    f"{v.e.target(q, cat)} {q['card']} {cat[q['month']]['magnitude']}"
                )
                token = 9
            else:
                db = need[0] == "facts"
                action = "FACT " + q["name"] if db else "WEB " + q["month"]
                token = v.s.r.SELECT[0 if db else 1]
            records.append(([token, 2], (action, 2, True)))
            scores.append(
                [
                    float(token == v.s.r.SELECT[0]),
                    float(token == v.s.r.SELECT[1]),
                    float(token == 9),
                    9,
                ]
            )
        trial = {k: {"scores": scores, "records": records} for k in v.ARMS}

        def assess():
            return v.score(cases, trial, self.book, self.book.catalog)

        perfect = assess()
        self.assertEqual(r.totals(r.summarize(perfect["1"], "first"))[:6], [24] * 6)
        i = next(
            i for i, (key, _, _) in enumerate(cases) if key[2:] == ("wrong", "lesson")
        )
        records[i] = (records[i][0], ("FACT Unknown", 2, True))
        actual = assess()
        self.assertEqual(
            r.totals(r.summarize(actual["1"], "lesson"))[:6], [24, 23, 24, 24, 24, 23]
        )
        rows, delta = r.tables("season", {"base": actual, "third": perfect})
        self.assertEqual((len(rows), len(delta)), (24, 20))
        scores[i][0] = -1
        self.assertRaises(ValueError, assess)

    def test_no_dependence_on_teacher_outcomes(self):
        jobs = list(campaign.plan())
        for year in v.YEARS:
            for layout in v.LAYOUTS:
                task = v.job(year, layout)
                self.assertEqual(jobs.count(task), 1)
                self.assertIn(v.s.marker(24), task.requires)
                self.assertNotIn(v.t.marker("teacher"), task.requires)
