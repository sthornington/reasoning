from unittest import TestCase

import rule_anchor_errors as err
import rule_anchor_report as report
import rule_anchor_route as r
import rule_anchor_trial as trial


class Stages(TestCase):
    def test_unaided_overlap_keeps_the_domain_and_excludes_evidence(self):
        scores = {
            "answers": 6,
            "tokens": 140,
            "seconds": 3,
            "buffers": 5,
            "wins": {"game"},
            "groups": {"evidence": {0}, "logic": {0}, "order": {1}},
        }
        base = {"groups": {"evidence": set(), "logic": {0, 1}, "order": set()}}
        teacher = {"All pairs": (56, {("evidence", 0), ("logic", 0), ("logic", 1)})}
        line = report.reasoning_row("fresh", "update", scores, base, teacher)
        self.assertEqual(
            line,
            "| fresh | update | 6 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 140 | 3.00 | 5.00 |",
        )

    def test_lost_web_first_and_extra_are_distinct(self):
        q = {"need": "web", "name": "a", "month": "m"}
        outcome = {"minimal": False, "verdict": "YES"}

        def error(*pairs):
            return err.classify(q, [[*v, 1] for v in pairs], outcome)

        web = ("web", "m")
        self.assertEqual(error(("facts", "a")), "redundant")
        self.assertEqual(error(("facts", "b")), "first")
        self.assertEqual(error(web, ("facts", "a")), "extra")
        self.assertEqual(error(web, ("invalid", "")), "unfinished")
        self.assertEqual(error(web, ("answer", "YES a 2")), "citation")
        self.assertEqual(error(web, ("answer", "NO a 3")), "judgment")
        q["need"] = "both"
        self.assertEqual(error(("facts", "a"), ("web", "other")), "later")

    def test_no_double_counting_between_losses_and_retained(self):
        needs = {1: "both", 2: "web", 3: "web", 4: "web"}
        old = {1: "first", 2: "solved", 3: "solved", 4: "solved"}
        new = {1: "solved", 2: "redundant", 3: "judgment", 4: "solved"}
        grouped = err.compare(needs, old, new)
        self.assertEqual(grouped["both"][:5], [1, 0, 1, 1, 0])
        self.assertEqual(grouped["web"][:6], [3, 3, 1, 0, 2, 1])
        self.assertEqual(sum(grouped["web"][5:]), 2)
        self.assertRaises(ValueError, err.compare, needs, old, {**new, 4: "unknown"})
        self.assertRaises(ValueError, err.compare, needs, old, {})


class Route(TestCase):
    def test_roles_and_response_positions(self):
        group = [(k, list(range(21)), [3, 2]) for k in r.SKILLS]
        slots, kinds, phase = r.positions(group)
        self.assertEqual(len(set(slots)), (r.PROMPT + 2) * len(group))
        self.assertTrue(
            all((i >= 20) == flag for (_, i), flag in zip(slots, phase, strict=True))
        )
        masks = r.masks(kinds, phase)
        for i, kind in enumerate(kinds):
            self.assertEqual(masks["selective"][i], kind != "web")
            self.assertEqual(masks["reversed"][i], kind != "both")
            self.assertEqual(masks["response"][i], kind != "web" and phase[i])
        self.assertRaises(ValueError, r.masks, kinds, phase[:-1])
        self.assertRaises(ValueError, r.positions, [("web", [0], [1, 2])])

    def test_outside_the_protected_space(self):
        import torch

        torch.manual_seed(14)
        q = torch.eye(64)[:, :4]
        x = torch.zeros(12, 64)
        x[:, 0] = 1
        x[:, 4:16] = torch.eye(12)
        a = torch.zeros(4, 64).half()
        a[:, 0] = 1
        b = torch.eye(4).half()
        y = torch.zeros_like(a)
        kinds = ["both", "web", "reading"] * 4
        result = r.solve(x, q, (a, b), (y, b), r.masks(kinds, [False] * 6 + [True] * 6))
        for name, ((u, v), info) in result.items():
            self.assertTrue(torch.equal(v, b))
            self.assertLess(info[1], 1e-4)
            self.assertLess(float((u.float() @ q).abs().max()), 1e-5)
            expected = torch.tensor(
                r.masks(kinds, [False] * 6 + [True] * 6)[name]
            ).float()
            self.assertLess(
                float(((x @ u.float().T)[:, 0] - expected).abs().max()), 0.02
            )
        self.assertRaises(
            ValueError, r.solve, x, q, (a, b), (y, b + 1), r.masks(kinds, [True] * 12)
        )

    def test_deployed_jobs_and_restoration(self):
        tasks = list(trial.deployments(r, trial.ROUTE_RESET))
        self.assertEqual(len({x.marker for x in tasks}), 15)
        self.assertIn(r.anchor.DONE, r.job().requires)
        for arm in r.ARMS:
            for panel in trial.PANELS:
                dep = trial.job(arm, panel)
                self.assertIn(r.DONE, dep.requires)
                for control in ("plain", "after"):
                    self.assertIn(trial.marker(control, panel), dep.requires)
                if panel == "locked":
                    self.assertIn(
                        trial.holdout.marker(trial.holdout.TEACHER), dep.requires
                    )
                if panel in trial.live.PANELS:
                    self.assertIn(
                        dep.marker, trial.job(trial.ROUTE_RESET, panel).requires
                    )
