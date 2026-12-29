"""Counterfactual score and replay checks without reading real model replies."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import campaign
import season_trial as t


class Transfer(unittest.TestCase):
    def setUp(self):
        self.source = {
            "seed": 90,
            "observations": {
                k: {
                    "month": k,
                    "as_of": "test",
                    "id": f"example{i}",
                    "url": "https://earthquake.usgs.gov/test",
                    "magnitude": 6.5 + i / 10,
                }
                for i, k in enumerate(t.b.DATES)
            },
        }
        self.book = t.b.Book(self.source)

    def solved(self):
        v = self.book
        result = {}
        for label in t.LABELS:
            rows = []
            for q in t.panel(v, label):
                actions = [[k, t.e.keys(q)[k], 4] for k in t.e.NEEDS[q["need"]]]
                answer = f"{t.e.target(q, v.catalog)} {q['card']} {v.catalog[q['month']]['magnitude']}"
                rows.append(
                    {"uid": q["uid"], "actions": actions + [["answer", answer, 6]]}
                )
            result[label] = {"rows": rows, "seconds": 1, "switch": 0}
        return result

    def test_distinct_sources_and_contrasts(self):
        with patch.object(t, "read", return_value={}):
            self.assertTrue(t.inputs(self.book))
            with patch.object(t, "read", return_value=self.book.catalog):
                self.assertRaises(ValueError, t.inputs, self.book)
        with patch.object(t.b, "load", return_value=self.book):
            for i, name in enumerate(self.book.TOPICS):
                self.assertEqual(
                    json.loads(t.b.season_card(name))["text"], self.book.CARDS[i]
                )
            self.assertRaises(ValueError, t.b.season_card, "Z")
        for rec in self.source["observations"].values():
            rec["magnitude"] = 7
        self.assertRaises(ValueError, t.b.Book, self.source)

    def test_reading_and_search_cannot_be_interchanged(self):
        result = self.solved()
        scores = t.scores(result, self.book)
        for v in scores.values():
            self.assertEqual(
                [len(v[k]) for k in ("minimal", "reading", "pairs", "whole")],
                [120, 24, 60, 12],
            )
        actions = next(
            r["actions"] for r in result["first"]["rows"] if len(r["actions"]) == 3
        )
        actions.pop(0)
        updated = t.scores(result, self.book)
        self.assertEqual(len(updated["first"]["minimal"]), 119)
        self.assertEqual(len(updated["first"]["pairs"]), 59)
        self.assertEqual(updated["second"], scores["second"])

    def test_reject_changed_opening(self):
        doc = self.solved()
        data = {
            "state": 10128,
            "buffers": {"model": 100},
            "trials": {k: deepcopy(doc) for k in t.s.MODES},
        }
        with patch.object(t.b, "load", return_value=self.book):
            self.assertEqual(set(t.validate("24-matched", data)), set(t.s.MODES))
            data["trials"]["10"]["second"]["rows"][9]["actions"][0][2] += 1
            self.assertRaises(ValueError, t.validate, "24-matched", data)

    def test_no_dependency_on_teacher_replies(self):
        jobs = list(campaign.plan())
        for n in t.s.r.vote.slots.SIZES:
            for method in t.s.r.METHODS:
                j = t.job(f"{n}-{method}")
                self.assertEqual(jobs.count(j), 1)
                self.assertLess(jobs.index(t.s.job(n, method)), jobs.index(j))
                self.assertIn(t.READY, j.requires)
                self.assertNotIn(t.marker("teacher"), j.requires)
        self.assertLess(jobs.index(t.job("prepare")), jobs.index(t.job("teacher")))

    def test_summary_counts_teacher_losses_and_groups_linked_distractors(self):
        import season_report as p

        doc = self.solved()
        sol = t.scores(doc, self.book)
        scores = {k: deepcopy(sol) for k in t.s.MODES}
        data = {
            "trials": {"00": doc, "10": doc},
            "buffers": {"model": 123},
            "state": 10128,
        }
        scores["10"]["second"]["minimal"].pop()
        result = p.comparison(self.book, sol, {(24, "matched"): (scores, data)})
        self.assertEqual(len(set(p.groups(self.book).values())), 6)
        self.assertIn(
            "| 2.69B | Reworded | Original | Search | 119 | 0 | 1 | -1 | 0 | 1 |",
            "\n".join(result[1]),
        )
        replay = deepcopy(data)
        replay["trials"]["00"]["first"]["rows"][0]["actions"][0][2] += 1
        self.assertRaises(ValueError, p.compare_actions, data, replay)

    def test_thinking_teacher_keeps_same_cases_but_has_longer_budget(self):
        import season_report as p

        doc = self.solved()
        doc["first"]["rows"][0]["actions"][0][2] = 768
        with patch.object(t.b, "load", return_value=self.book):
            self.assertRaises(ValueError, t.validate, "teacher", doc)
            sol = t.validate("teacher-work", doc)["teacher"]
        scores = {k: sol for k in t.s.MODES}
        lines = p.source_rows(self.book, sol, {(24, "matched"): (scores, {})}, sol)
        self.assertTrue(
            any("Card then web | 48 | 48 | 48 | 48 | 48 | 48 | 0 |" in v for v in lines)
        )
        self.assertNotEqual(t.job("teacher-work").marker, t.job("teacher").marker)
        self.assertEqual(list(campaign.plan()).count(t.job("teacher-work")), 1)
