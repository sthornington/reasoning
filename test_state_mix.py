"""Tests for causal composition at fixed rank and independent deployment."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import layer_reserve as z
import state_mix as m
import state_tools as tools
import state_transfer as fresh


class Mix(unittest.TestCase):
    def test_selection(self):
        base = [0.0] * 36
        sites = [[float(1 + i)] * 36 for i in range(m.N)]
        selections = m.plans(base, sites)
        self.assertEqual(selections[m.WEAK], list(range(m.COUNT)))
        self.assertEqual(selections[m.SELECTED], list(range(m.N - m.COUNT, m.N)))
        self.assertEqual(selections, m.plans(base, sites))
        self.assertEqual(len(set(selections[m.RANDOM])), m.COUNT)
        self.assertRaises(ValueError, m.plans, base[:-1], sites)
        self.assertRaises(ValueError, m.plans, base, sites[:-1])
        self.assertRaises(ValueError, m.plans, base, sites[:-1] + [[float("nan")] * 36])

    def test_rank_and_optimality(self):
        import torch

        rng = torch.Generator().manual_seed(832)
        a, c = [torch.randn((2, 13), generator=rng) for _ in range(2)]
        b, d = [torch.randn((8, 2), generator=rng) for _ in range(2)]
        left, right = m.projected((a, b), (c, d))
        self.assertEqual(left.shape, a.shape)
        self.assertEqual(right.shape, b.shape)
        mean = (b @ a + d @ c) / 2
        u, s, v = torch.linalg.svd(mean, full_matrices=False)
        torch.testing.assert_close(right @ left, (u[:, :2] * s[:2]) @ v[:2])
        # A rotation of the two factors does not change the actual update.
        p, q = m.projected((a, b), (-a, -b))
        torch.testing.assert_close(q @ p, b @ a)

    def test_swap_uses_current_inputs(self):
        import torch

        modules = [torch.nn.Linear(2, 2, bias=False) for _ in range(2)]
        layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=x)) for x in modules]
        for layer in modules:
            layer.weight.data.copy_(torch.eye(2))
        a = [(torch.eye(2), torch.eye(2))] * 2
        b = [(torch.eye(2), -torch.eye(2))] * 2
        x = torch.tensor([[1.0, 1.0]])

        def run():
            return modules[1](modules[0](x))

        with patch.object(m.s.n.base.core, "layers_of", return_value=layers):
            with m.swap(None, a, b, {1}):
                torch.testing.assert_close(run(), -3 * x)
            self.assertTrue(torch.equal(run(), x))
            self.assertFalse(any(mod._forward_hooks for mod in modules))

    def test_routing(self):
        import torch

        with (
            patch.object(m.x.base.s, "WEB", (0, 1)),
            patch.object(m.x.base.s, "ANSWER", (2, 3)),
        ):
            logits = torch.tensor(
                [
                    [4.0, 0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 4.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0, 1.0, 0.0],
                ]
                * 12
            )
            scores = m.observation(logits)
            self.assertEqual(scores["all"], 12)
            self.assertGreater(min(scores["margin"]), 0)
            logits[4, 4] = 15
            self.assertEqual(m.observation(logits)["all"], 11)

    def test_schedule(self):
        quick = list(tools.jobs("direct", m.FILES))
        deferred = list(tools.jobs("deliberating", m.FILES))
        for k, q, l, r, f in zip(
            m.FILES,
            quick,
            deferred,
            z.jobs(m.FILES),
            fresh.trials(m.FILES),
            strict=True,
        ):
            self.assertIn(m.DONE, q.requires)
            self.assertIn(m.DONE, r.requires)
            self.assertIn(q.marker, l.requires)
            self.assertIn(r.marker, f.requires)
            self.assertEqual(f.marker, fresh.marker(k))
            self.assertIn(k, z.EDITS)

    def test_parent_union_by_condition(self):
        import state_report

        both = ("x", "absent", False)
        first = ("x", "other", True)
        new = ("x", "present", False)
        a = {"tools": {both, first}}
        b = {"tools": {both}}
        c = {"tools": {first, new}}
        rows = {"steps": (a, None), "answers": (b, None), m.SELECTED: (c, None)}
        self.assertFalse(state_report.conditional_routes(c, {}, 24))
        lines = state_report.conditional_routes(c, rows, 24)
        self.assertIn("2 distinct decisions", lines[2])
        self.assertIn("| Selected six | 0 | 1 | 1 | 1 | 1 |", lines)
        c["tools"].add(("x", "reading", False))
        self.assertRaises(ValueError, state_report.conditional_routes, c, rows, 24)

    def test_evidence_sensitivity(self):
        import state_contrast as c
        import state_report as r

        def pair(match, other):
            return {"margin": [15, -match, other] * 12}

        a, b = pair(-2, 2), pair(1, 5)
        self.assertEqual(c.averages(a), (4, 0))
        self.assertEqual(c.averages(b), (4, 3))
        self.assertEqual(r.group_effects(a, b), [(4, 1.5)] * 6)
        data = {
            "scores": {"steps": {"discovery": a}},
            "single": [pair(1, -1), b, a] + [pair(1, 2)] * (m.N - 3),
        }
        self.assertEqual(c.select(data), {"loss": 0, "shift": 1, "quiet": 2})
        self.assertRaises(ValueError, c.split, {"margin": [0] * 35})
        self.assertRaises(ValueError, c.split, {"margin": [float("nan")] * 36})

    def test_crossed_catalogs(self):
        import state_contrast as c
        import state_report as r

        selections = {"loss": 2, "shift": 0, "quiet": 22}
        cell = {"margin": [1, 2, 1] * 12, "right": [12, 12, 12], "all": 12}
        inputs = {
            f"{b}-{p}-{i}": [] for b in c.BOOKS for p in c.PHRASES for i in (0, 1)
        }
        data = {
            "scores": {
                k: {p: cell for p in m.x.PANELS}
                for k in ("steps", "answers", m.SELECTED)
            }
        }
        values = {arm: dict.fromkeys(inputs, cell) for arm in c.ARMS}
        c.validate(values, data, inputs)
        with (
            patch.object(c, "DONE") as path,
            patch.object(c, "checked", return_value=(values, selections)),
        ):
            path.exists.return_value = True
            out = r.contrast_report()
            self.assertIn("| Replace layer 2 | C | +0.000 | 0 | +0.000 | 0 | 0 |", out)
            self.assertIn(
                "| Worked steps | A | +3.00 | +3.00 | -0.50 | -0.50 | 0 | 24 | 24 |",
                out,
            )
        values["steps"]["B-II-0"] = {**cell, "all": 1}
        self.assertRaises(ValueError, c.validate, values, data, inputs)
        self.assertEqual(c.job().requires, (m.DONE,))

    def test_single_deployments(self):
        import state_sites as sites

        self.assertEqual(sites.combine([1, 2, 3], [4, 5, 6], [0, 2]), [4, 2, 6])
        for bad in ([1, 1], [-1], [3]):
            self.assertRaises(ValueError, sites.combine, [1, 2, 3], [4, 5, 6], bad)
        self.assertRaises(ValueError, sites.combine, [1], [], [0])
        self.assertEqual(sites.job().requires, (sites.c.DONE,))
        for k in sites.FILES:
            self.assertIn(k, z.EDITS)
            self.assertIs(tools.EXPORTS[k], sites)
            a = next(tools.jobs("direct", [k]))
            self.assertIn(sites.DONE, a.requires)
            self.assertIn(a.marker, next(tools.jobs("deliberating", [k])).requires)
            b = next(z.jobs([k]))
            self.assertIn(sites.DONE, b.requires)
            self.assertIn(b.marker, next(fresh.trials([k])).requires)

    def test_first_lookup_gates_second_action(self):
        import state_report as r

        panel = [
            {"uid": k, "name": "n", "above": True, "condition": k}
            for k in m.x.CONDITIONS
        ]
        wins = {("n", k, True) for k in ("present", "other")}
        rows = [
            {
                "uid": k,
                "actions": [
                    ["facts", "n", 4],
                    ["answer" if k == "present" else "web", "", 3],
                ],
            }
            for k in m.x.CONDITIONS
        ]
        out = r.paired_actions(panel, rows, wins)
        self.assertEqual((out["matched"], out["both"], out["complete"]), (1, 1, 1))
        rows[0]["actions"][0][0] = "web"
        rows[1]["actions"][1][0] = "web"
        out = r.paired_actions(panel, rows, set())
        self.assertEqual(
            (out["first"], out["web"], out["matched"], out["both"]), (0, 1, 1, 0)
        )
        rows[2]["actions"][0][1] = "different"
        self.assertEqual(r.paired_actions(panel, rows, set())["matched"], 0)
        self.assertRaises(ValueError, r.paired_actions, panel, rows[::-1], set())
        self.assertRaises(ValueError, r.paired_actions, panel[:-1], rows[:-1], set())
