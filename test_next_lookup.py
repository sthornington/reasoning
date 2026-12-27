import json
import unittest
from collections import Counter
from unittest.mock import patch

import torch

import lookup_report
import lookup_trial as t
import next_lookup as x


class ScaleTransfer(unittest.TestCase):
    def test_selection_does_not_use_wrong_month(self):
        with (
            patch.object(x.base.s, "WEB", (0, 1)),
            patch.object(x.base.s, "ANSWER", (2, 3, 4, 5)),
        ):
            logits = torch.zeros(36, 8)
            logits[::3, 0] = 7
            logits[1::3, 3] = 6
            logits[2::3, 1] = 7
            a = x.scores(logits)
            self.assertEqual(a["correct"], [12, 12, 12])
            self.assertEqual(a["whole"], 12)
            logits[2::3, 5] = 15
            b = x.scores(logits)
            self.assertEqual(a["criterion"], b["criterion"])
            self.assertEqual(b["whole"], 0)
            logits[::3, 3] = 15
            logits[1::3, 1] = 15
            c = x.scores(logits)
            self.assertLess(c["criterion"], a["criterion"])
            self.assertEqual((c["early"], c["extra"]), (12, 12))
            self.assertRaises(ValueError, x.scores, logits[:-1])

    def test_campaign_and_card_coverage(self):
        import campaign
        import live_reserve as live

        plan = list(campaign.plan())
        jobs = {w.key: w for w in plan}
        self.assertEqual(len(plan), len(jobs))
        self.assertIn(x.job(), plan)
        self.assertIn(x.DONE, jobs["second-lookup-fit"].requires)
        self.assertEqual(x.TRAINED, jobs["second-lookup-fit"].marker)
        self.assertNotEqual(x.TRAINED, x.DONE)
        self.assertIn(x.DONE, jobs["second-lookup-cost"].requires)
        self.assertEqual(
            set(lookup_report.lookup_cost.FILES),
            set(t.FILES) - {"teacher"} - set(x.FITS),
        )
        self.assertLess(
            plan.index(jobs["live-rank-reply-reserve"]),
            plan.index(jobs["live-lookup-top-reserve"]),
        )
        for k in x.FILES:
            self.assertEqual(x.e.rev.student_file(k), x.path(k))
            self.assertEqual(live.portable_format(k), k)
            self.assertIn(x.completed(k), jobs[f"{k}-records-direct"].requires)
            self.assertIn(x.completed(k), jobs[f"{k}-rules-direct"].requires)
            self.assertIn(
                x.h.marker(k, "direct"), jobs[f"continue-{k}-direct"].requires
            )
            self.assertIn(
                t.marker(k, "direct"), jobs[f"continue-{k}-deliberating"].requires
            )
            self.assertIn(x.completed(k), jobs[f"live-{k}-reserve"].requires)
            self.assertIn(
                live.path(x.SOURCE, "reserve"), jobs[f"live-{k}-reserve"].requires
            )
            self.assertIn("paired-cards-" + k + "-direct", jobs)
            self.assertIn("quick-logic-" + k, jobs)
        self.assertRaises(ValueError, x.path, x.SOURCE)

    def test_refits_reuse_the_exact_sites(self):
        import lookup_train as train

        names = [
            f"blk.{i}.{kind}_norm.weight" for i in range(26) for kind in ("attn", "ffn")
        ]
        effects = x.f.select({k: i / 52 for i, k in enumerate(names)})
        plan = {"sites": {**effects, "all": sorted(names)}}
        for k, key in zip(x.FITS, ("top", "random", "all"), strict=True):
            self.assertEqual(train.sites(plan, k), plan["sites"][key])
            self.assertEqual(x.completed(k), x.TRAINED)
        for k in x.TRANSFERS:
            self.assertEqual(x.completed(k), x.DONE)
            self.assertRaises(ValueError, train.sites, plan, k)


class MatchedObservations(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.catalog = {
            f"2023-{i:02d}": {
                "month": f"2023-{i:02d}",
                "id": str(i),
                "magnitude": 6.8 + i / 10,
            }
            for i in range(1, 13)
        }

    def test_balanced_and_crossed(self):
        self.assertTrue(t.design(self.catalog))
        qs = t.panel()
        self.assertEqual(
            Counter(q["condition"] for q in qs), dict.fromkeys(t.ROLES, 24)
        )
        for q in qs:
            self.assertNotIn(q["name"], q["others"])
            text = t.render(q, [], self.catalog)[1]
            self.assertEqual(
                t.book.NUMBERS[q["name"]]
                in [
                    a.split()[-1].rstrip(".")
                    for a in text.splitlines()
                    if "Catalog card" in a
                ],
                q["condition"] == "reading",
            )
            if q["condition"] == "other":
                match = next(
                    o
                    for o in qs
                    if o["condition"] == "present"
                    and o["month"] == q["observation"]
                    and o["above"] == q["above"]
                )
                self.assertNotEqual(q["name"], match["name"])
                self.assertEqual(
                    text.splitlines()[1:],
                    t.render(match, [], self.catalog)[1].splitlines()[1:],
                )

    async def test_complete_and_wrong_actions(self):
        responses = {}
        for q in t.panel():
            history = []
            for kind in x.e.NEEDS[q["need"]]:
                arg = x.e.keys(q)[kind]
                responses[t.render(q, history, self.catalog)] = (
                    "FACT " if kind == "facts" else "WEB "
                ) + arg
                history.append((kind, arg))
            value = self.catalog[q["month"]]["magnitude"]
            responses[t.render(q, history, self.catalog)] = (
                f"{x.e.target(q, self.catalog)} {q['card']} {value}"
            )
        self.assertEqual(len(responses), 216)

        class Model:
            def generate(self, ps, limit):
                return [(responses[p], 12, True) for p in ps]

        async def call(tool, **args):
            if tool == "peak_event":
                return self.catalog[args["month"]]
            return json.loads(t.book.paired_exhibit(**args))

        rows = await x.e.assess(
            Model(), call, "direct", self.catalog, t.panel(), t.book, render=t.render
        )
        scores = t.score(rows, self.catalog, "direct")
        self.assertEqual(len(lookup_report.subject_switch(scores)), 24)
        self.assertEqual(len(lookup_report.successes(scores)), 72)
        self.assertTrue(all(len(s["wins"]) == 24 for s in scores.values()))
        i = next(i for i, q in enumerate(t.panel()) if q["condition"] == "other")
        rows[i]["actions"].pop(1)
        j = next(i for i, q in enumerate(t.panel()) if q["condition"] == "present")
        rows[j]["actions"].insert(1, ["web", t.panel()[j]["month"], 9])
        changed = t.score(rows, self.catalog, "direct")
        self.assertEqual(len(lookup_report.successes(changed)), 70)
        switched = lookup_report.subject_switch(changed)
        subject = t.panel()[i]
        partner = t.book.TOPICS[t.book.TOPICS.index(subject["name"]) ^ 1]
        self.assertNotIn((partner, subject["above"]), switched)
        self.assertEqual(changed["other"]["early"], 1)
        self.assertEqual(changed["present"]["extra"], 1)
        self.assertEqual(len(changed["other"]["wins"]), 23)
        self.assertEqual(len(changed["present"]["wins"]), 23)
        self.assertEqual(changed["present"]["grounded"], 24)
        self.assertEqual(changed["other"]["sufficient"], 23)
        q = t.panel()[i]
        rows[i]["actions"][0] = ["web", t.book.MONTHS[q["others"][0]], 10]
        decoy = t.score(rows, self.catalog, "direct")["other"]
        self.assertEqual((decoy["decoy"], decoy["first"], decoy["early"]), (1, 23, 0))
        self.assertRaises(ValueError, t.score, rows[::-1], self.catalog, "direct")
