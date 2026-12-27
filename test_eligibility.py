"""Check controlled order changes, path completeness, replay and deployment scheduling."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import eligibility as e
import eligibility_path as path
from compact_transfer import PATH_EDITS, jobs, model
from width_study import SEEDS


class EligibilityTests(unittest.TestCase):
    def test_separation_can_hide_damage_to_the_winner(self):
        from eligibility_report import paired_objectives

        def project(cell):
            return [[cell, cell], [cell, cell]]

        base = [project([2, 3, 4, 6])] * 2
        forward = [project([-1, 3, 5, 3]), project([2, 3, 6, 8])]
        self.assertEqual(paired_objectives(forward, base), ([3, 0], [-1, 2]))
        with self.assertRaises(ValueError):
            paired_objectives(forward[:1], base)

    def test_complete_counterfactuals(self):
        seen = set()
        for split, qs in e.generate().items():
            names = {q.name for q in qs}
            self.assertFalse(seen.intersection(names))
            seen.update(names)
            self.assertEqual(len(names), e.PANELS[split][0])
            self.assertEqual(len(qs), len(names) * 32)
            self.assertEqual(len(qs), len({q.user for q in qs}))
            for i, q in enumerate(qs):
                x, y, z = q.user.splitlines()
                self.assertEqual(qs[i ^ 16].user, f"{y}\n{x}\n{z}")
                self.assertEqual(qs[i ^ 16].gold, q.gold)
                self.assertEqual(qs[i ^ 3].gold, q.gold)
                for bit in (1, 2, 4, 8):
                    new = qs[i ^ bit]
                    self.assertEqual(
                        sum(
                            a != b
                            for a, b in zip(
                                q.user.split(), new.user.split(), strict=True
                            )
                        ),
                        1,
                    )
                    self.assertEqual(
                        new.gold != q.gold,
                        bit in (1, 2) or (bit == 4) == (q.role in ("read", "closed")),
                    )

    def test_audit_pair_units(self):
        qs = e.generate()["audit"]
        rows = [{"uid": q.uid, "text": q.gold, "length": 6, "done": True} for q in qs]
        self.assertEqual([len(x) for x in e.score(rows)[:3]], [768, 384, 24])
        for i in (1, 17, 33):
            rows[i]["text"] = "A 456"
        rows[0]["done"] = False
        hits, pairs, projects, losses, cuts = e.score(rows)
        self.assertEqual(
            (len(hits), len(pairs), len(projects), losses, cuts),
            (764, 381, 22, [2, 1], 1),
        )
        with self.assertRaises(ValueError):
            e.score(rows[::-1])

    def test_signed_contrast_and_nonsaturation(self):
        import torch

        x = torch.tensor([0.0, 1.0, 1.0, 0.0] * 8)
        obs = path.grid(x)
        self.assertEqual(list(obs.shape), [1, 2, 2, 2])
        self.assertTrue((obs[..., 0] == 1).all())
        self.assertTrue((obs[..., 1] == 0).all())
        logits = torch.tensor([[120.0, 98.0, -31.0, -56.0]], requires_grad=True)
        y = path.margin(logits)
        self.assertGreater(y.item(), 150.0)
        y.sum().backward()
        self.assertGreater(logits.grad[0, 0].item(), 0.99)
        self.assertLess(logits.grad[0, 2].item(), -0.99)
        with self.assertRaises(ValueError):
            path.grid(x[:-1])

    def test_winner_effect_separates_bias_from_sensitivity(self):
        import torch

        qs = e.generate()["replicate"]
        z = torch.zeros(len(qs), 4)
        z[:, 0] = 7
        base = path.replication_grid(z)
        self.assertEqual(base.shape, (24, 2, 2, 4))
        torch.testing.assert_close(base[..., 2:].mean(-1), torch.zeros(24, 2, 2))
        for i, q in enumerate(qs):
            z[i, 0] += (
                2 if q.gold.startswith("A") else -2 if q.gold.startswith("B") else 99
            )
        changed = path.replication_grid(z)
        torch.testing.assert_close(
            changed[..., 2:] - base[..., 2:], torch.full((24, 2, 2, 2), 2.0)
        )
        torch.testing.assert_close(changed[:1], path.replication_grid(z[:32]))

    def test_two_branch_derivatives_and_rollback(self):
        import torch

        def layers(a, b):
            blocks = []
            for factor in (a, b):
                m = torch.nn.Linear(1, 1, bias=False)
                m.requires_grad_(False).weight.fill_(factor)
                blocks.append(SimpleNamespace(mlp=m))
            return blocks

        left, right = layers(2, 3), layers(4, 7)

        def response(layers, b):
            x = b[0]
            for m in layers:
                x = m.mlp(x)
            total = x.sum((1, 2))
            zero = torch.zeros_like(total)
            return torch.stack([total, total, zero, zero], dim=-1)

        b = (torch.ones(16, 3, 1), None, torch.ones(16, dtype=torch.long))
        self.assertEqual(response(left, b)[0, 0].item(), 18.0)
        with (
            patch.object(path, "layers_of", side_effect=lambda x: x),
            patch.object(path, "response", side_effect=response),
        ):
            g = path.integrated(left, right, [0, 1], [b, b])
            self.assertEqual(list(g.shape), [1, 2, 2, 2, 26, 2])
            # (2+2t)(3+4t). Integrated terms for one token are 10 and 12.
            # The reference uses exact arithmetic, whereas logsumexp uses float32.
            torch.testing.assert_close(
                g[0, 0, 0, 0, :2],
                torch.tensor([[20.0, 10.0], [24.0, 12.0]]),
                rtol=2e-6,
                atol=0.0,
            )
            torch.testing.assert_close(
                g.sum((-1, -2)), torch.full((1, 2, 2, 2), 66.0), rtol=2e-6, atol=0.0
            )
        with (
            self.assertRaisesRegex(RuntimeError, "injected"),
            path.blend(left, right, [0, 1], torch.ones(2, 16, 2), b[2]),
        ):
            self.assertTrue(torch.equal(response(left, b), response(right, b)))
            raise RuntimeError("injected")
        self.assertTrue(all(not m.mlp._forward_hooks for m in left))
        self.assertEqual(response(left, b)[0, 0].item(), 18.0)

    def test_sites_are_robust_to_order_and_locked(self):
        scores = [[[i, 0]] * 4 for i in range(26)]
        scores[19] = [[100, 0], [100, 0], [100, 0], [-2, 0]]
        sites = list(range(20))
        arms = path.select(scores, sites)
        self.assertEqual(arms["path"], [18, 17, 16, 15])
        self.assertEqual(arms["pathweak"], [0, 1, 2, 3])
        self.assertEqual(len({i for v in arms.values() for i in v}), 12)
        self.assertEqual(set(arms), set(PATH_EDITS))
        with patch.object(
            path, "checked", return_value={"meta": {"eligible": sites}, "arms": arms}
        ):
            self.assertEqual(
                path.arms_for(
                    {"seed": SEEDS[1], "eligible": sites, "original": [0, 1, 2, 3]},
                    scores[::-1],
                )["path"],
                arms["path"],
            )
        scores[5][0] = [float("inf"), 0.0]
        with self.assertRaises(ValueError):
            path.select(scores, sites)

    def test_complete_schedule(self):
        from campaign import plan
        from dispatch_portable import jobs as deploy
        from reasoning_guard import job as guard
        from thinking_tools import job as tools

        runs = list(plan())
        self.assertEqual(runs.count(e.job("teacher")), 1)
        for s in SEEDS:
            self.assertEqual(runs.count(path.job(s)), 1)
            for arm in PATH_EDITS:
                build = next(jobs(s, [arm]))
                self.assertIn(path.location(s), build.requires)
                self.assertLess(runs.index(path.job(s)), runs.index(build))
                self.assertIn(guard(model(s, arm)), runs)
                self.assertIn(tools(model(s, arm)), runs)
            for name in e.students(s):
                self.assertIn(e.job(name), runs)
        for arm in ("mentor", "path"):
            for f in deploy(("BF16", "Q4_K_M"), names=(model(SEEDS[0], arm),)):
                self.assertIn(f, runs)

    def test_discovery_and_replication_are_separate(self):
        from eligibility_report import path_table

        meta = {"seed": SEEDS[0], "eligible": list(range(20)), "original": [0, 1, 2, 3]}
        scores = [[[i, 0.0]] * 4 for i in range(26)]
        arms = path.arms_for(meta, scores)

        def panel(n, mismatch, match):
            return [
                [[[mismatch, match] + ([1, 2] if n == 24 else [])] * 2] * 2
                for _ in range(n)
            ]

        d = {
            "scores": scores,
            "meta": meta,
            "arms": arms,
            "predicted": panel(12, 0, 2),
            "observed": panel(12, 0, 3),
            "before": panel(24, 0, 0),
            "wide": panel(24, 0, 0),
            "groups": {
                arm: {
                    "forward": panel(24, -1, 2 if arm == "path" else 1),
                    "reverse": panel(24, 2, 1),
                }
                for arm in arms
            },
        }
        with (
            patch.object(path, "read", return_value=d),
            patch.object(path, "info", return_value=meta),
        ):
            output = path_table(path.checked(SEEDS[0]), SEEDS[0])
            self.assertIn("error was 1.00", output[2])
            self.assertTrue(
                any(
                    "| -1.00 | +2.00 | +3.00 | -1.00 | 24 | +1.00 |" in s
                    for s in output
                )
            )
            for s in output:
                if s.startswith("|"):
                    self.assertIn(s.count("|"), (14, 10))
            d["groups"]["path"]["forward"].pop()
            with self.assertRaisesRegex(ValueError, "replication"):
                path.checked(SEEDS[0])

    def test_first_action_does_not_credit_supplied_command(self):
        from argument_report import name_choices
        from argument_study import panel, protocol

        questions = panel("test")
        data = {"protocol": protocol("test"), "free": [], "prefix": []}
        for i, q in enumerate(questions):
            data["free"].append(
                {
                    "uid": q.uid,
                    "done": True,
                    "text": ("NO" if i % 8 == 2 else "WEB" if i % 8 == 4 else q.gold),
                }
            )
            if i % 8 < 6:
                data["prefix"].append(
                    {"uid": q.uid, "done": True, "text": q.gold.split()[1]}
                )
        self.assertEqual(name_choices(data, "test"), (80, 40, 40, 0, 80, 160, 80, 0))
        data["prefix"].reverse()
        with self.assertRaises(ValueError):
            name_choices(data, "test")
