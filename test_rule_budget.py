from unittest import TestCase
from unittest.mock import patch

import rule_anchor_trial as trial
import rule_budget_files as f
import rule_budget_report as report
import rule_product_alone as alone
from test_rule_product_trade import toy

b = f.b


def results(n=5):
    return {k: [[j < n, 0.5] for j in range(b.SIZE)] for k in b.SKILLS}


class Budget(TestCase):
    def test_equal_cost(self):
        self.assertEqual(len(b.pairs()), 13)
        self.assertEqual(sorted(x for pair in b.pairs() for x in pair), b.q.LAYERS)
        for s in f.STUDIES:
            for decisions in ([0] * 13, [1] * 13, [2] * 13, [j % 3 for j in range(13)]):
                removed = b.layout(s.budget, decisions)
                self.assertEqual(sum(removed), 26 * (33 - s.budget))
                self.assertEqual(
                    sum(removed[i] for i in b.anchor.SITES), 16 * (33 - s.budget)
                )
            self.assertRaises(ValueError, b.layout, s.budget, [0] * 12)

    def test_worst_skill_first(self):
        base = results()
        bad = results(7)
        bad["arithmetic"] = results(3)["arithmetic"]
        even = results(4)
        self.assertLess(b.rank(base, even), b.rank(base, bad))
        self.assertEqual(b.best(base, [bad, even, even]), 1)
        self.assertEqual(b.best(base, [base] * 3), 0)

    def test_combination_losses(self):
        def rec(*values):
            return {
                "logic": [[i in values, 0.2] for i in range(5)],
                "product": [[True, 0.2]],
            }

        # Only question 1 fails both alone and assembled. Question 2 fails in combination.
        counts = report.interaction(
            rec(0, 1, 2, 3), [rec(0, 2, 3), rec(1, 2, 3, 4)], rec(0, 3, 4)
        )
        self.assertEqual(counts, (5, 2, 2, 1, 1, 1, 2))

    def test_contribution(self):
        import torch

        torch.manual_seed(1453)
        x = torch.randn(17, 12)
        w = torch.randn(7, 12)
        gram = b.output_gram(x, w, 2)
        old = [0, 4]
        extra = b.extra_drops(gram, old, 3)
        by = {
            j: float(
                (
                    x[:, j * 2 : j * 2 + 2] @ w[:, j * 2 : j * 2 + 2].T
                    + sum(
                        x[:, k * 2 : k * 2 + 2] @ w[:, k * 2 : k * 2 + 2].T for k in old
                    )
                )
                .square()
                .sum()
            )
            for j in (1, 2, 3, 5)
        }
        self.assertEqual(extra, sorted([*old, min(by, key=by.get)]))

    def test_replay(self):
        import torch

        e, batch, _, old = toy()
        batch[1][2, :] = 2
        batches = dict.fromkeys(b.SKILLS, batch)
        wide = b.core.remember(e)
        copies = [
            {j: b.slice_layer(w, old, list(range(j)), 2) for j in (0, 1, 2)}
            for w in wide
        ]
        with (
            torch.no_grad(),
            patch.object(b.anchor, "SITES", [0, 1]),
            patch.object(b.q, "LAYERS", [0, 1]),
            patch.dict(b.OPTIONS, {3: ((1, 1), (0, 2), (2, 0))}),
            b.change(e, copies, [0, 0]),
        ):
            base, run = b.cache(e, batches)
        with (
            torch.no_grad(),
            patch.object(b.anchor, "SITES", [0, 1]),
            patch.object(b.q, "LAYERS", [0, 1]),
            patch.dict(b.OPTIONS, {3: ((1, 1), (0, 2), (2, 0))}),
        ):
            trials = b.survey(e, copies, batches, base, run, 3)
            self.assertEqual(trials[0]["alone"], trials[0]["joint"])
            for i, opt in enumerate(b.OPTIONS[3]):
                with b.change(e, copies, opt):
                    self.assertEqual(
                        b.choice.measure(e, batches), trials[0]["joint"][i]
                    )
            for orig, final in zip(wide, b.core.remember(e), strict=True):
                self.assertTrue(
                    all(x.equal(y) for x, y in zip(orig, final, strict=True))
                )

    def test_audit(self):
        s = f.STUDIES[0]
        reference = {"bytes": 10**9, "parameters": 2 * 10**9}
        base = dict.fromkeys(b.STAGES, results())
        record = {
            "baseline": base,
            "trials": [
                {"alone": [results()] * 3, "joint": [results()] * 3, "choice": [0, 0]}
                for _ in b.pairs()
            ],
            "plans": [{str(n): list(range(n)) for n in b.DEPTHS} for i in b.q.LAYERS],
            "files": {
                name: {
                    "widths": [6144] * 26,
                    "parameters": reference["parameters"] + 4 * 16 * (6144 + 3072),
                    "bytes": reference["bytes"] + 500,
                    "adapter": 500,
                    "tests": base,
                }
                for name in s.ARMS
            },
        }
        with patch.object(f.narrow, "layout", return_value=[list(range(9))] * 26):
            f.validate(s, record, reference)
            record["trials"][2]["choice"][1] = 1
            self.assertRaises(ValueError, f.validate, s, record, reference)
            record["trials"][2]["choice"][1] = 0
            record["files"][s.ARMS[1]]["bytes"] += 1
            self.assertRaises(ValueError, f.validate, s, record, reference)

    def test_jobs(self):
        for s in f.STUDIES:
            self.assertEqual(len(list(trial.deployments(s, s.reset))), 8)
            for method, work in zip(s.ARMS, alone.jobs(s.ARMS), strict=True):
                self.assertIn(s.DONE, work.requires)
                self.assertEqual(alone.paths(method), (s.model(method), s.path(method)))
                self.assertIn(
                    trial.marker("during", "fresh"), trial.job(method, "fresh").requires
                )
