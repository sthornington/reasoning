"""Exercise the exchange controls against real forward passes on a tiny Ministral."""

import unittest

import torch

import projection_exchange as x


class Exchange(unittest.TestCase):
    def test_flip_changes_only_the_difference(self):
        before = torch.arange(40).reshape(4, 5, 2).float()
        delta = before.flip(0) * 2
        fitted = before + delta
        swapped = x.exchange(before, fitted)
        self.assertTrue(torch.equal(swapped - before, delta[[1, 0, 3, 2]]))
        self.assertTrue(torch.equal(x.exchange(before, swapped), fitted))
        self.assertRaises(ValueError, x.exchange, before[:3], fitted[:3])
        self.assertRaises(ValueError, x.differences, before[:, 0][:1])

    def test_score_needs_both_gains_and_depth_matched_control(self):
        panel = {
            "energy": [4, 4],
            "cut": [4, 4],
            "layers": {str(i): [[1, 1], [4, 4]] for i in range(26)},
        }
        panel["layers"]["0"] = [[9, 9], [100, 100]]
        panel["layers"]["1"] = [[0, 0], [0, 0]]
        self.assertEqual(x.score(panel, 0), -0.5)
        self.assertEqual(x.score(panel, 1), 0)
        self.assertEqual(x.score(panel, 2), 0.25)
        self.assertEqual(x.select(panel), ([2, 6, 13, 19], [1, 7, 14, 20]))
        self.assertRaises(ValueError, x.error, panel, [0, float("nan")])

    def test_same_as_weight_replacement_and_no_residual_hooks(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(13741)
            body = Ministral3ForCausalLM(cfg).eval().model
            payload = (
                torch.randint(3, 60, (6, 20)),
                (torch.arange(6), torch.tensor([12, 12, 16, 16, 19, 19])),
            )
            start = x.forward(body, payload)
            weights = [layer.mlp.down_proj.weight.clone() * -2 for layer in body.layers]
            reference = x.differences(start)
            trial = x.screen(body, payload, reference, weights, list(range(4)))
            import selection_matched

            changes = selection_matched.measure(
                body, payload, reference, weights, {"skill": {"selected": [0, 1, 2, 3]}}
            )
            self.assertEqual(set(changes["losses"]), {"0", "1", "2", "3", "0,1,2,3"})
            for i, layer in enumerate(body.layers):
                w = layer.mlp.down_proj.weight
                old = w.clone()
                w.copy_(weights[i])
                expected = x.losses(x.forward(body, payload), reference)
                w.copy_(old)
                own, swap = trial["layers"][str(i)]
                self.assertEqual(own, expected)
                self.assertEqual(changes["losses"][str(i)], expected)
                self.assertNotEqual(own, swap)
            self.assertTrue(torch.equal(start, x.forward(body, payload)))
            self.assertRaises(
                RuntimeError,
                x.screen,
                body,
                payload,
                reference,
                [weights[0][:, :2]],
                [0],
            )
            self.assertTrue(torch.equal(start, x.forward(body, payload)))

    def test_physical_dependencies(self):
        import campaign

        jobs = list(campaign.plan())
        order = {j.key: i for i, j in enumerate(jobs)}
        self.assertEqual(len(jobs), len(order))
        for n in x.t.WIDTHS:
            task = x.job(n)
            self.assertIn(x.r.marker(n), task.requires)
            self.assertLess(order[x.r.job(n).key], order[task.key])
            for k in x.keys(n):
                self.assertEqual(x.t.receipt(k), task.marker)
                for prefix, source in (
                    ("layer-reserve-", task.key),
                    ("state-tool-direct-", task.key),
                    ("work-repeat-", "layer-reserve-" + k),
                    ("independent-direct-", "state-tool-direct-" + k),
                    ("independent-deliberating-", "state-tool-direct-" + k),
                ):
                    job = jobs[order[prefix + k]]
                    dep = jobs[order[source]]
                    self.assertIn(dep.marker, job.requires)
                    self.assertLess(order[source], order[job.key])

    def test_measured_inputs_are_held_out(self):
        import stream_balance as s

        used = {q.prompt for q in s.fresh()}
        for seed, _, _ in x.PANELS.values():
            prompts = {q.prompt for q in s.fresh(seed)}
            self.assertFalse(used & prompts)
            used.update(prompts)

    def test_lost_answers_are_partitioned_and_ids_match(self):
        import refit_report

        def sample(i, text, correct):
            return {"uid": str(i), "pred": text, "done": bool(text), "correct": correct}

        prior = [sample(i, str(i), True) for i in range(10)]
        teacher = prior.copy()
        teacher[8] = sample(8, "wrong", False)
        after = prior.copy()
        after[3] = sample(3, "2", False)
        after[4] = sample(4, "wrong", False)
        after[6] = sample(6, "", False)
        after[8] = sample(8, "", False)
        self.assertEqual(refit_report.changes(after, prior, teacher), [1, 1, 1, 1])
        self.assertRaises(ValueError, refit_report.changes, after, prior, teacher[::-1])

    def test_report_keeps_the_discovery_choices(self):
        import projection_exchange_report as rep

        def panel(special):
            return {
                "energy": [4] * 32,
                "cut": [4] * 32,
                "layers": {
                    str(i): [[1 if i == special else 4] * 32, [4] * 32]
                    for i in range(26)
                },
            }

        rows = rep.matched_scores(panel(3), panel(4))
        self.assertEqual(
            rows[:2], [[3, "Selected", 0.25, 0, 0, 0], [0, "Quiet", 0, 0, 0, 0]]
        )
        self.assertEqual(
            rep.reduction(panel(3), [4] * 32, [1] * 32), [32, 0.5, 0.5, 0.5]
        )

    def test_excluding_a_skill_recomputes_both_norms(self):
        import exchange_answers as a
        import projection_exchange_report as rep

        chosen = [1 if q.domain == "evidence" else 9 for q in a.cases()[::2]]
        rows = list(
            rep.by_domain({"cut": [4] * 32, "energy": [4] * 32}, chosen, [16] * 32)
        )
        self.assertEqual(rows[-1], ["evidence", 8, 0.5, 1.5, -0.5, 0.5])
        self.assertEqual(rows[0][:4], ["balance", 0, -0.5, 0.5])
        self.assertRaises(ValueError, list, rep.by_domain({"cut": []}, chosen, []))

    def test_error_control_ignores_exchange_and_checks_receipts(self):
        import campaign
        import projection_gain as plain

        panel = {
            "energy": [1],
            "cut": [1],
            "layers": {str(i): [[0.5], [1]] for i in range(26)},
        }
        panel["layers"]["3"] = [[0.25], [0.01]]
        self.assertEqual(plain.select(panel), [3, 6, 13, 19])
        self.assertEqual(x.select(panel)[0], [0, 6, 13, 19])
        panel["layers"]["3"][1][0] = 1
        self.assertEqual(plain.select(panel), x.select(panel)[0])
        jobs = {j.key: j for j in campaign.plan()}
        for n in x.t.WIDTHS:
            k = plain.key(n)
            self.assertEqual(x.t.receipt(k), plain.marker(n))
            self.assertEqual(plain.job(n).requires, (x.marker(n),))
            for prefix in ("state-tool-direct-", "layer-reserve-", "exchange-answer-"):
                self.assertIn(plain.marker(n), jobs[prefix + k].requires)

    def test_paired_width_ranks(self):
        import projection_exchange_report as report

        measurements = {str(i): [[1 + i], [30]] for i in range(26)}
        panel = {"energy": [1], "cut": [17], "layers": measurements}
        other = {
            **panel,
            "layers": {str(i): measurements[str(25 - i)] for i in range(26)},
        }
        self.assertFalse(report.across({24: panel}))
        summaries = report.across({24: panel, 14: other})
        self.assertIn("| Gain | 16 | 16 | 6 | -1.0000 |", summaries)
        self.assertIn("| Exchange | 26 | 26 | 26 | -1.0000 |", summaries)
