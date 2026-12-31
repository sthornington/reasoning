import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dense_finish_context as c
import dense_finish_context_report as report


def render(q, calls, catalog):
    return "system", "\n".join(
        [
            q["q"],
            *(f"Catalog card {v}" for v in q["others"]),
            *(key for _, key in calls),
            "result",
        ]
    )


def panels():
    out = []
    for j in range(2):
        questions = []
        for i in range(12):
            for above in (True, False):
                for extra in (True, False):
                    questions.append(
                        {
                            "need": "both",
                            "q": str(above),
                            "uid": len(questions),
                            "name": str(i),
                            "others": ["old", "another"],
                            "threshold": 7.2,
                            "month": "m",
                            "card": "174",
                            "above": above,
                            "observation": extra,
                        }
                    )
        out.append(
            SimpleNamespace(
                panel=lambda q=questions: q,
                render=render,
                book=SimpleNamespace(MONTHS={}),
            )
        )
    return out


class ContextTest(unittest.TestCase):
    def setUp(self):
        for hook in (
            patch.object(c, "read", return_value={"m": {"magnitude": 7.2}}),
            patch.object(c, "panels", side_effect=panels),
        ):
            hook.start()
            self.addCleanup(hook.stop)

    def test_history_variants(self):
        xs = list(c.cases())
        self.assertEqual(len(xs), 384)
        history, question, cards, both = [x["user"].splitlines() for x in xs[:4]]
        self.assertEqual(history[1:], question[1:])
        self.assertNotEqual(history[0], question[0])
        self.assertEqual(cards, [history[0], *history[3:]])
        self.assertEqual(both, [question[0], *history[3:]])

    def test_whole_groups_and_polarity(self):
        rows = [[q["gold"] + " 174 7.2", 10, True] for q in c.cases()]
        rows[1] = ["NO 174 7.2", 10, True]
        self.assertEqual(len(c.assess(rows, 24)["groups"]), 23)
        scores = list(report.counts(c.assess(rows, 24)))
        self.assertEqual(scores[0][1:], (48, 48, 96, 48, 48, 96, 24, 0, 0))
        self.assertEqual(scores[1][1:], (47, 49, 96, 47, 48, 95, 23, 0, 1))
        with self.assertRaises(ValueError):
            c.assess(rows[:-1], 24)

    def test_answer_replay_only_when_both_calls_succeeded(self):
        data = {}
        for name, panel in zip(("first", "second"), c.panels(), strict=True):
            data[name] = {
                "rows": [
                    {
                        "uid": q["uid"],
                        "actions": [
                            ["facts", q["name"], 1],
                            ["web", "m", 1],
                            ["answer", "YES 174 7.2", 10],
                        ],
                    }
                    for q in panel.panel()
                ]
            }
        catalog = {"runs": {c.t.e.STATIC: {c.t.FIRST: {"data": data}}}}
        answers = [["YES 174 7.2", 10, True]] * 384
        self.assertEqual(report.adjudicate(catalog, answers), (96, 0))
        data["first"]["rows"][0]["actions"][1][1] = "wrong"
        data["first"]["rows"][1]["actions"][2][2] = 11
        self.assertEqual(report.adjudicate(catalog, answers), (95, 1))

    def test_rollback_needs_all_edits(self):
        runner = c.runner()
        req = {j.marker: j.requires for j in c.jobs()}
        self.assertEqual(len(req), 12)
        for k in c.FILES:
            reset = runner.marker(f"{k}-restore")
            for arm in c.ARMS[:-1]:
                self.assertIn(runner.marker(f"{k}-{arm}"), req[reset])
