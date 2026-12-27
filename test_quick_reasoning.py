import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import quick_reasoning as q


class QuickReasoning(unittest.IsolatedAsyncioTestCase):
    async def test_game_and_problem_replay(self):
        labels = {case.prompt: case.answer for case in q.live.fresh()}

        class Engine:
            def generate(self, questions, budget):
                return [
                    (labels.get(prompt, "!"), 5, True) for system, prompt in questions
                ]

        result = await q.evaluate(Engine(), q.MODE)
        scores = q.score(result)
        self.assertEqual(len(scores["pairs"]), 112)
        self.assertEqual(len(scores["games"]), 0)
        self.assertEqual(sum(map(len, scores["groups"].values())), 112)
        with (
            TemporaryDirectory() as tmp,
            patch.object(q, "ROOT", Path(tmp)),
            patch.object(q, "spec", return_value={"version": 1}),
        ):
            q.save("example", result, {})
            self.assertEqual(scores, q.checked("example"))
            data = q.read(q.marker("example"))
            data["result"]["rows"][0]["length"] = 6
            q.write(q.marker("example"), data)
            self.assertRaises(ValueError, q.checked, "example")
        result["games"][0]["correct"] = True
        self.assertRaises(ValueError, q.score, result)
        result["games"][0]["correct"] = False
        result["moves"][0][0] = "wrong"
        self.assertRaises(ValueError, q.score, result)
        self.assertEqual(len(list(q.jobs())), len(q.FILES))

    def test_report_keys(self):
        keys = ("balance", "order", "riddle", "rule", "grid", "logic", "evidence")
        stats = {
            "pairs": set(),
            "games": set(),
            "groups": {key: set() for key in keys},
            "cut": 0,
        }
        with (
            patch.object(q, "checked", return_value=stats),
            patch.object(q, "marker") as marker,
            patch.object(q, "long_teacher", return_value=stats),
        ):
            marker.return_value.exists.return_value = True
            lines = q.report()
            self.assertTrue(any("120B teacher, 768" in r for r in lines))
