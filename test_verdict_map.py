import unittest

import torch

import verdict_map as v
import verdict_report as report


class VerdictTests(unittest.TestCase):
    def test_direction_and_threshold(self):
        sign = torch.tensor([1.0, -1, -1, 1, 1, 1, -1, -1])
        signal = v.interaction(sign)
        self.assertTrue(torch.equal(signal, torch.tensor([[1.0, 0]])))
        for nuisance in (
            torch.ones_like(sign),
            torch.tensor([1.0, 0, 1, 0] * 2),
            torch.tensor([1.0, 1, 0, 0] * 2),
        ):
            self.assertTrue(torch.equal(signal, v.interaction(sign + 7 * nuisance)))
        flipped = sign.view(-1, 2).flip(1).reshape(-1)
        self.assertTrue(torch.equal(signal, -v.interaction(flipped)))
        self.assertEqual(
            v.shifts({"base": [{"margin": [5, 3]}], "a": [{"margin": [2, 2]}]}, "a"),
            [2],
        )

    def test_selection(self):
        groups = v.choose([[1, 0, 4, -4, -0.2, 3]], block=2)
        self.assertEqual(groups["verdict"], [[2, 5]])
        self.assertEqual(groups["quiet"], [[1, 4]])
        self.assertRaises(ValueError, v.choose, [[float("inf"), 0]], 1)
        self.assertRaises(ValueError, v.choose, [[1, 0]], 2)

    def test_matched_final_steps(self):
        rows = []
        for q in v.p.lookup.panel():
            actions = [[k, v.e.keys(q)[k], 4] for k in v.e.NEEDS[q["need"]]]
            actions.append(["answer", "YES 123 7.0", 6])
            rows.append({"uid": q["uid"], "actions": actions})
        self.assertEqual(report.outcomes(rows), [36, 36, 0, 0, 0])
        ids = [
            i
            for i, q in enumerate(v.p.lookup.panel())
            if q["need"] == "both" and q["above"]
        ]
        rows[ids[0]]["actions"][-1][1] = "NO 123 7.0"
        rows[ids[1]]["actions"][-1] = ["invalid", "", 3]
        rows[ids[2]]["actions"].pop(0)
        self.assertEqual(report.outcomes(rows), [35, 33, 0, 1, 1])
