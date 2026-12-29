from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import rule_anchor_flip as flip
import rule_anchor_logic as logic
import rule_anchor_trial as trial
import rule_anchor_turn as turn


class Assignment(TestCase):
    def test_no_changes_beyond_work(self):
        before = [[[[1], [5, 2]]] * 12, [[[6], [7, 8, 35, 9, 2]]] * 4]
        after = [before[0], [[[6], [8, 7, 35, 9, 2]]] * 4]
        steps = turn.lessons.STEPS
        self.assertEqual(turn.matched([before] * steps, [after] * steps), 176)
        for bad in (
            before,
            [[], after[1]],
            [after[0], [[[6], [9, 7, 35, 8, 2]]] * 4],
            [after[0], [[[6], [1, 7, 35, 9, 2]]] * 4],
        ):
            self.assertRaises(ValueError, turn.matched, [before] * steps, [bad] * steps)

    def test_angles_in_product_space(self):
        import torch

        torch.manual_seed(471)

        def draw():
            return torch.randn(4, 32).half(), torch.randn(24, 4).half()

        def product(pair):
            a, b = pair
            return b.double() @ a.double()

        u, v = draw(), draw()
        edits, g = turn.products(u, v)
        t, r = product(u), product(v)
        orthogonal = r - t * ((r * t).sum() / t.square().sum())
        plus = product(edits["toward"])
        minus = product(edits["away"])
        self.assertGreater(((plus - minus) * orthogonal).sum(), 0)
        self.assertLess(abs((plus - t).norm() - (minus - t).norm()) / t.norm(), 0.001)
        self.assertLess(
            ((plus + minus) * ((1 + turn.STEP**2) ** 0.5 / 2) - t).norm() / t.norm(),
            0.001,
        )
        self.assertRaises(ValueError, turn.products, u, u)
        g[-1] *= -1
        self.assertRaises(ValueError, turn.check_geometry, g)

    def test_control_counts_and_file_sizes(self):
        observations = [[64, 8, 0.2, 0.3]] * 8

        def file(name):
            return {
                "sha256": name,
                "bytes": (4 if name in turn.EDITS else 2) * turn.fit.PARAMETERS + 1000,
                "predictions": observations,
            }

        theta = turn.STEP
        c = (1 + theta * theta) ** -0.5
        d = (2 - 2 * c) ** 0.5
        data = {
            "files": {n: file(n) for n in turn.ARMS},
            "geometry": [[0.0, 1.0, d, -c * theta, 1.0, d, c * theta]]
            * len(turn.anchor.SITES),
            "changes": 176,
            "training": [[0.4, 0.5]] * turn.lessons.STEPS,
        }
        turn.validate(data, file("during"))
        data["files"]["toward"]["bytes"] += 1
        self.assertRaises(ValueError, turn.validate, data, file("during"))

    def test_registered_files(self):
        for arm in turn.ARMS:
            for panel in trial.PANELS:
                task = trial.job(arm, panel)
                self.assertIn(turn.DONE, task.requires)
                self.assertIn(trial.marker(turn.PARENT, panel), task.requires)
        compared = [flip.job(k) for k in flip.ARMS]
        for k, job in zip(flip.ARMS, compared, strict=True):
            if k in turn.ARMS:
                self.assertIn(turn.DONE, job.requires)
            if k != flip.RESET:
                self.assertIn(job.marker, compared[-1].requires)
            self.assertIn(flip.switch.marker("teacher"), job.requires)
        self.assertRaises(ValueError, flip.job, "unseen")


class Rules(TestCase):
    def test_scores_are_based_on_proposed_answer(self):
        from cognition import puzzles

        for domain, _, text, answer in puzzles(count=4):
            if domain != "logic":
                continue
            self.assertEqual(logic.classify(text, answer, answer.upper()), 1)
            self.assertEqual(logic.classify(text, answer, ""), "invalid")
            self.assertRaises(ValueError, logic.classify, text, "invalid", answer)
            self.assertRaises(
                ValueError, logic.classify, text + " extra", answer, answer
            )

    def test_switch_axes_and_intersection(self):
        examples = flip.switch.validate_cases()["eval"]
        rows = [{"uid": q.uid, "done": True, "pred": q.answer} for q in examples]
        hits = {q.uid: True for q in examples}
        for i in (0, 1):
            hits[examples[i].uid] = False
            rows[i]["pred"] = "unknown"
        data = {"rows": rows}
        results = flip.outcomes(examples, data, hits)
        self.assertEqual([len(v) for v in results["logic"].values()], [46, 23, 22, 11])
        self.assertEqual([len(v) for v in results["riddle"].values()], [48, 24, 24, 12])
        hits[examples[0].uid] = True
        self.assertRaises(ValueError, flip.outcomes, examples, data, hits)

    def test_summary_of_identical_responses(self):
        groups = {
            skill: {k: {1, 2} for k in ("Answers", "Rule", "Clues", "Family")}
            for skill in flip.SKILLS
        }
        doc = {
            "rows": [{"pred": "a", "done": True}] * 96,
            "buffers": {"model": 25},
            "calls": [[11, []]],
        }
        for item in doc["rows"]:
            item["length"] = 12
        with (
            patch.object(flip, "checked", return_value=(doc, groups)),
            patch.object(
                flip, "marker", return_value=SimpleNamespace(exists=lambda: True)
            ),
        ):
            report = flip.report()
        self.assertTrue(any("0 of 96" in line for line in report))
        self.assertTrue(
            any("away | toward | logic | Family" in line for line in report)
        )
