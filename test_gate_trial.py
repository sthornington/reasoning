"""Checks for the held-out catalog, source selection and complete trajectories."""

import json
import unittest
from collections import Counter
from unittest.mock import patch

import gate_report
import gate_trial as u


class TestIndependent(unittest.TestCase):
    def setUp(self):
        self.cat = {
            month: {
                "id": "sample",
                "magnitude": 6.8 if int(month[-2:]) in u.book.LOW else 7.2,
            }
            for month in u.book.MONTHS.values()
        }

    def test_records_and_binding(self):
        self.assertTrue(u.inputs(self.cat))
        for i, name in enumerate(u.book.TOPICS):
            self.assertEqual(
                json.loads(u.book.gate_card(name)),
                {"index": i, "text": u.book.CARDS[i]},
            )
        self.assertRaises(ValueError, u.book.gate_card, "Unknown")
        panel = u.panel()
        self.assertEqual(
            Counter(q["condition"] for q in panel), dict.fromkeys(u.CONDITIONS, 24)
        )
        for q in panel:
            _, text = u.render(q, [], self.cat)
            needed = u.e.NEEDS[q["need"]]
            self.assertEqual(q["name"] + " exhibit." in text, "facts" not in needed)
            self.assertEqual("USGS " + q["month"] in text, "web" not in needed)
            self.assertEqual(text.count("Catalog card "), 2)
        for v in self.cat.values():
            v["magnitude"] = 7.2
        self.assertRaises(ValueError, u.inputs, self.cat)

    def test_minimal_and_complete(self):
        rows = []
        for q in u.panel():
            calls = [[kind, u.e.keys(q)[kind], 3] for kind in u.e.NEEDS[q["need"]]]
            answer = f"{u.e.target(q, self.cat)} {q['card']} {self.cat[q['month']]['magnitude']}"
            rows.append({"uid": q["uid"], "actions": calls + [["answer", answer, 6]]})

        def check():
            with patch.object(u, "read", return_value=self.cat):
                v = u.score(rows, "direct")
            return [
                len(v[k])
                for k in ("first", "correct", "minimal", "pairs", "reading", "whole")
            ]

        self.assertEqual(check(), [120, 120, 120, 60, 24, 12])
        i, q = next((i, q) for i, q in enumerate(u.panel()) if q["need"] == "catalog")
        rows[i]["actions"].insert(1, ["web", q["month"], 3])
        self.assertEqual(check(), [120, 120, 119, 59, 24, 11])
        j = next(i for i, q in enumerate(u.panel()) if q["need"] == "read")
        rows[j]["actions"] = [["cutoff", "", 24]]
        self.assertEqual(check()[:5], [120, 120, 119, 59, 23])
        rows.reverse()
        self.assertRaises(ValueError, check)

    def test_schedule_and_reporting(self):
        jobs = [*u.jobs(), u.reference()]
        self.assertEqual(len(jobs), 2 * (len(u.FILES) - 1) + 1)
        self.assertEqual(len(jobs), len({j.key for j in jobs}))
        for k in u.FILES:
            if k != "teacher":
                long = next(t for t in jobs if t.marker == u.marker(k, "deliberating"))
                self.assertIn(u.marker(k, "direct"), long.requires)
        result = {
            key: set()
            for key in ("first", "correct", "minimal", "pairs", "reading", "whole")
        }

        def empty_replay(path):
            panel = u.panel() if path is ff.return_value else u.t.task.panel()
            rows = [{"uid": q["uid"], "actions": [["cutoff", "", 24]]} for q in panel]
            return {"data": {"rows": rows}}

        with (
            patch.object(u, "marker") as ff,
            patch.object(u, "checked", return_value=(result, {})),
            patch.object(
                gate_report.card_order_report, "read", side_effect=empty_replay
            ),
            patch(
                "work_mask.checked",
                return_value={k: {"removed": 0.1} for k in u.t.order.MASKS},
            ),
        ):
            ff.return_value.exists.return_value = True
            lines = gate_report.independent("direct", 24)
            self.assertIn(
                "| 120B teacher | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | – | – |", lines
            )
            self.assertIn(
                "| Intact, masked repair | Independent | Misleading | 0 | 0 | 0 | 0 | 0 | 0 |",
                lines,
            )

    def test_teacher_overlap_is_question_specific(self):
        self.assertFalse(gate_report.retained({}, 24))
        scores = {"teacher": ({1, 2}, {2}, {3}), u.t.INTACT: ({2, 4}, set(), {3, 5})}
        self.assertIn(
            "| Intact | 1 / 1 / 1 | 0 / 1 / 0 | 1 / 0 / 1 |",
            gate_report.retained(scores, 24),
        )

    def test_group_counts_keep_related_exhibits_together(self):
        a, b, c, d, e = u.book.TOPICS[:5]
        turns = {key: set() for key in ("minimal", "reading", "pairs")}
        mapped = {
            **turns,
            "minimal": {(a, "wrong", True), (b, "wrong", False), (e, "card", True)},
        }
        parent = {
            **turns,
            "minimal": {(d, "card", True), (c, "card", False), (e, "wrong", False)},
        }
        lines = gate_report.group_report(
            {"guard-strong": (mapped, {}), u.h.PARENT: (parent, {})}, 24
        )
        self.assertIn("| Layer 0 parent | 1 / 4 / 1 | 0 / 6 / 0 | 0 / 6 / 0 |", lines)
