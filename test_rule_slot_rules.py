from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import rule_slot_rules as r


class Slots(TestCase):
    def test_partial_rules_and_worked_control(self):
        for seed in range(12):
            items = r.cases(seed)
            self.assertEqual(len(items), 96)
            self.assertEqual(len({t.prompt for t in items}), 96)
            for i in range(0, 96, 8):
                row = items[i : i + 8]
                self.assertEqual(
                    [x.answer for x in row[:4]], [x.answer for x in row[4:]]
                )
                self.assertNotEqual(row[0].answer, row[1].answer)
                self.assertEqual(row[2].answer, row[3].answer)
                self.assertEqual(len(set(row[0].answer)), 4)
                self.assertEqual(len(set(row[2].answer)), 3)
                for item in row:
                    lines = item.prompt.splitlines()
                    possible = set(r.ORDERS)
                    for line in lines[1:3]:
                        x, y = line.rstrip(".").split(" becomes ")
                        valid = {p for p in r.ORDERS if r.apply(x, p) == y}
                        self.assertEqual(len(valid), 2)
                        possible &= valid
                    self.assertEqual(len(possible), 1)
                    self.assertEqual(
                        r.apply(lines[-1].split()[2], possible.pop()), item.answer
                    )

    def test_runtime_and_roster(self):
        draw, teacher, *jobs = r.jobs()
        self.assertIn(r.cold.d.READY, draw.requires)
        self.assertEqual(len(set(r.ROLES)), 9)
        self.assertTrue(set(r.ROLES) <= set(r.cold.ROLES))
        self.assertIn(draw.marker, teacher.requires)
        for j in jobs:
            self.assertIn(teacher.marker, j.requires)
            self.assertIn("flock", j.command)

    def test_pair_grading_and_input_seal(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with (
                patch.multiple(
                    r, ROOT=root, DRAW=root / "draw", INPUTS=root / "inputs"
                ),
                patch.object(r, "roster", return_value={}),
            ):
                draw = {"seed": 13, "models": {}}
                r.write(r.DRAW, draw)
                tasks = r.cases(13)
                prompts = r.live.pr.prompts(tasks, [])
                ids = [[n] for n in range(len(prompts))]
                pin = r.digest((prompts, ids))
                doc = {
                    "cases": r.digest(tasks),
                    "draw": r.digest(draw),
                    "tokens": {"digest": pin, "ids": ids},
                }
                r.write(r.INPUTS, doc)
                plan = {
                    "role": r.TEACHER,
                    "batch": 24,
                    "mode": "ordinary",
                    "cases": doc["cases"],
                    "layouts": r.digest((r.live.GAME, [])),
                    "inputs": pin,
                }
                rows = [
                    {
                        "uid": q.uid,
                        "domain": q.domain,
                        "pred": q.answer,
                        "correct": True,
                        "done": True,
                        "length": 5,
                    }
                    for q in tasks
                ]
                rows[0].update(pred="?", correct=False)
                data = {
                    "rows": rows,
                    "games": [],
                    "plan": plan,
                    "digest": r.digest(tasks),
                    "calls": [[1, [[5, "native"]] * 24]] * 4,
                    "buffers": {},
                }
                data["checksum"] = r.digest(data)
                r.write(r.marker(r.TEACHER), data)
                with patch.object(r, "plan", return_value=plan):
                    scores, _ = r.checked(r.TEACHER)
                    self.assertEqual(scores["induce-change"], set(range(1, 12)))
                    self.assertIn(
                        "| teacher | induce | both | 11 | 11 | 11 | 0 | 0 |", r.report()
                    )
                    ids[1] = [300]
                    self.assertRaises(ValueError, r.verify_inputs, doc)
