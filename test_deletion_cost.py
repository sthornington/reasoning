"""Check the removal price against independent primal solves and actual weight changes."""

import unittest
from types import SimpleNamespace

import torch

import deletion_cost as d


class DeletionCost(unittest.TestCase):
    def test_unfitted_controls_and_identical_fit_settings(self):
        self.assertEqual(
            d.block_indices([[0, 3], [1, 3]], 4, 2), [[2, 3, 4, 5], [0, 1, 4, 5]]
        )
        self.assertRaises(ValueError, d.block_indices, [[0, 1]], 4, 2)
        self.assertRaises(ValueError, d.block_indices, [[0, 0, 3]], 4, 2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91177)
            X = torch.randn(39, 30)
            W = torch.randn(5, 30)
            ids, refit = d.compress(X, W, 20, "impact", block=2)
            self.assertTrue(torch.equal(d.fixed_columns(X, W, ids, "sameblock"), refit))
            for control in ("rawindividual", "recode"):
                self.assertTrue(
                    torch.equal(d.fixed_columns(X, W, ids, control), W[:, ids])
                )
            self.assertRaises(ValueError, d.fixed_columns, X, W, ids, "impact")

    def test_control_precedes_measured_decision(self):
        import campaign
        import exchange_answers as e

        jobs = list(campaign.plan())
        indices = {j.key: i for i, j in enumerate(jobs)}
        self.assertEqual(len(jobs), len(indices))
        for width in d.t.WIDTHS:
            self.assertEqual(d.controls(width)[-1], d.r.keys(width)[0])
            for k in d.controls(width):
                job = d.job(k)
                self.assertIn(k, e.FILES)
                self.assertIn(d.marker(d.key(width, "impact")), job.requires)
                answer = indices["exchange-answer-" + k]
                self.assertLess(indices[job.key], answer)
                self.assertIn(job.marker, jobs[answer].requires)
                if k != d.controls(width)[-1]:
                    for prefix in (
                        "state-tool-direct-",
                        "independent-direct-",
                        "layer-reserve-",
                        "work-repeat-",
                        "independent-deliberating-",
                    ):
                        self.assertLess(indices[job.key], indices[prefix + k])

    def test_repricing_protects_the_last_copy_of_a_signal(self):
        # Individually cheap deletions can jointly destroy an entire input direction.
        inputs = torch.eye(3, dtype=torch.double)[:, [0, 0, 1, 2]]
        down = torch.tensor([[1, 1, 0.5, 0.6]], dtype=torch.double)

        def run(rule):
            keep, fit = d.compress(inputs, down, 2, rule, block=1)
            residual = inputs @ down.T - inputs[:, keep] @ fit.T
            return keep.tolist(), float(residual.square().sum())

        first, one = run("once")
        again, repeated = run("refresh")
        self.assertEqual(first, [2, 3])
        self.assertEqual(again, [0, 3])
        self.assertLess(repeated, one)

    def test_report_counts_replacements_and_pools_squared_error(self):
        import deletion_report as rep

        self.assertEqual(rep.pooled([[1, 4, 9, 1], [8, 0, 7, 15]]), [0.75, 0.5, 1.0])
        self.assertRaises(ValueError, rep.pooled, [[1, 2, 3, 0]])
        self.assertEqual(rep.overlap([[0, 1], [2, 3]], [[0, 2], [2, 3]]), [1, 4, 1])
        self.assertRaises(ValueError, rep.overlap, [[0], [2]], [[0]])
        record = {
            "local": [[3, 1, 4, 1], [2, 1, 1, 1]],
            "energy": [1] * 32,
            "unpacked": [1] * 32,
            "losses": [4] * 32,
        }
        self.assertEqual(
            rep.packing(record), [2, 1, 1, 0, "-1.00000", "-1.00000 to -1.00000"]
        )

    def test_cost_equals_independent_removal_and_refit(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(97314)
            inputs = torch.randn(14, 11, dtype=torch.double)
            inputs[:, 2] = inputs[:, 4]
            inputs[:, 6] = 0
            down = torch.randn(6, 11, dtype=torch.double)
            output = inputs @ down.T
            damping = d.penalties(inputs)

            def value(ids):
                x, w, p = inputs[:, ids], down[:, ids], damping[ids]
                best = torch.linalg.solve(
                    x.T @ x + torch.diag(p), x.T @ output + w.T * p[:, None]
                )
                cost = (output - x @ best).square().sum() + (
                    (best - w.T).square() * p[:, None]
                ).sum()
                return best.T, cost

            for active in (list(range(11)), [0, 1, 2, 4, 5, 6, 7, 10]):
                fitted, costs = d.solve(
                    inputs[:, active], down[:, active], output, damping[active]
                )
                expected, old = value(active)
                torch.testing.assert_close(fitted, expected)
                for i, site in enumerate(active):
                    _, new = value([v for v in active if v != site])
                    torch.testing.assert_close(
                        costs[i], new - old, atol=1e-9, rtol=1e-8
                    )
            self.assertRaises(ValueError, d.solve, inputs, down, output, -damping)

    def test_nested_budgets_and_explicit_tie_rule(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(14)
            inputs = torch.randn(12, 27, dtype=torch.double)
            weights = torch.randn(5, 27, dtype=torch.double)
            for rule in d.RULES:
                first, _ = d.compress(inputs, weights, 16, rule, block=4)
                keep, fit = d.compress(inputs, weights, 8, rule, prior=first, block=4)
                both, expected = d.compress(inputs, weights, 8, rule, block=4)
                self.assertTrue(torch.equal(keep, both))
                self.assertTrue(torch.equal(fit, expected))
                d.validate_indices([keep.tolist()], 8, 27, 1, [first.tolist()])
            self.assertEqual(
                d.ordered_keep(torch.arange(5), torch.ones(5), 3).tolist(), [0, 1, 2]
            )
            self.assertRaises(
                ValueError, d.compress, inputs, weights, 11, "refresh", block=4
            )
            self.assertRaises(ValueError, d.validate_indices, [[0, 0]], 2, 4, 1)
            self.assertRaises(
                ValueError, d.validate_indices, [[0, 1]], 2, 4, 1, [[0, 2, 3]]
            )

    def test_wide_intervention_restores_full_model(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=48,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(27423)
            engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())
            body = d.t.core.backbone_of(engine)
            payload = (
                torch.randint(3, 60, (6, 19)),
                (torch.arange(6), torch.full((6,), 18)),
            )
            old = d.x.forward(body, payload)
            original = d.t.core.remember(engine)
            selected = torch.stack([torch.arange(0, 48, 2) for _ in original])
            edits = [(a[::2], b[::2], c[:, ::2].contiguous()) for a, b, c in original]
            losses = d.forward(engine, payload, old, edits, selected, check=True)
            self.assertGreater(sum(losses), 0)
            self.assertTrue(torch.equal(old, d.x.forward(body, payload)))
            bad = selected.clone()
            bad[1, 0] = 1
            self.assertRaisesRegex(
                ValueError,
                "disagree",
                d.forward,
                engine,
                payload,
                old,
                edits,
                bad,
                check=True,
            )
            self.assertTrue(torch.equal(old, d.x.forward(body, payload)))

    def test_export_precedes_generation_and_tool_jobs(self):
        import campaign

        jobs = list(campaign.plan())
        order = {job.key: i for i, job in enumerate(jobs)}
        self.assertEqual(len(order), len(jobs))
        for n in d.t.WIDTHS:
            for k in d.keys(n):
                job = d.job(k)
                self.assertEqual(d.t.receipt(k), job.marker)
                for prefix in (
                    "exchange-answer-",
                    "state-tool-direct-",
                    "layer-reserve-",
                ):
                    idx = order[prefix + k]
                    self.assertIn(job.marker, jobs[idx].requires)
                    self.assertLess(order[job.key], idx)
                if n == 14:
                    self.assertIn(d.marker(d.key(24, d.t.role(k)[1])), job.requires)
