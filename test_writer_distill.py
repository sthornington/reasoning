"""Controls for distilling next-token probabilities on matched writer contexts."""

import unittest
from types import SimpleNamespace

import torch

import writer_distill as w


class Writer(unittest.TestCase):
    def test_identical_resamples(self):
        values = [[0.2] * 16, [0.4] * 16, [1.6] * 16]
        self.assertAlmostEqual(w.average(values)[1], 0.5)
        self.assertEqual(
            w.compare(values, values), ["+0.0000", "+0.0000 to +0.0000"] * 2
        )

    def test_swap_keeps_history_even_with_different_prompt_lengths(self):
        qs = [[1, 3, 34], [1, 7, 8, 9, 34]]
        work = [[4, 5, 6], []]
        for change in (False, True):
            ids, (idx, pos) = w.prepare(qs, work, change, "cpu")
            for i in range(len(qs)):
                prefix = qs[i ^ int(change)]
                self.assertEqual(ids[i, : pos[i, -1] + 1].tolist(), prefix + work[i])
                self.assertEqual(pos[i, 0], len(prefix) - 1)
                self.assertEqual(ids[idx[i], pos[i, -1]], (prefix + work[i])[-1])
        self.assertEqual(w.work_prefix([8, 35, 7, 2]), [8])
        self.assertEqual(w.work_prefix([7, 2, 11]), [7])
        self.assertRaises(ValueError, w.work_prefix, [1, 5])
        self.assertRaises(ValueError, w.prepare, qs, [[35], []], False, "cpu")

    def test_counterfactual_metric(self):
        truth = torch.tensor([[[0.7, 0.3]], [[0.3, 0.7]]])
        partner = 1 - truth
        kl, error, total = w.distances(truth, partner, truth, partner)
        self.assertAlmostEqual(kl[0], 0)
        self.assertEqual(error, [0])
        kl, error, _ = w.distances(truth, partner, partner, truth)
        self.assertGreater(kl[0], 0)
        self.assertAlmostEqual(error[0] / total[0], 4)
        self.assertRaises(ValueError, w.distances, truth, partner, truth[:1], partner)

    def test_gradients_and_rollback(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            cfg = Ministral3Config(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=48,
                num_hidden_layers=3,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                pad_token_id=11,
            )
            model = Ministral3ForCausalLM(cfg).eval().requires_grad_(False)
            engine = SimpleNamespace(model=model)
            qs = [[1, 3 + i, 34] for i in range(w.BATCH)]
            work = [[12, 7, 19, 33]] * len(qs)
            batch = w.prepare(qs, work, False, "cpu")
            old = w.logits(engine, batch)
            self.assertTrue(
                torch.equal(
                    old, model(input_ids=batch[0], use_cache=False).logits[batch[1]]
                )
            )
            with w.intervention(engine, torch.full((3, 16), 0.25)):
                goal = w.logits(engine, batch).softmax(-1)
            delta, losses = w.train(engine, qs, work, goal, "cpu")
            self.assertLess(losses[-1], losses[0])
            self.assertTrue((delta.abs().sum(1) > 0).all())
            self.assertLessEqual(delta.abs().max(), w.BOUND)
            self.assertTrue(torch.equal(old, w.logits(engine, batch)))
            self.assertFalse(any(x.grad is not None for x in model.parameters()))
            with self.assertRaises(RuntimeError), w.intervention(engine, delta):
                raise RuntimeError("stop")
            self.assertTrue(torch.equal(old, w.logits(engine, batch)))

    def test_coverage(self):
        import campaign

        plan = list(campaign.plan())
        jobs = {j.key: j for j in plan}
        self.assertEqual(len(jobs), len(plan))
        self.assertEqual(len(w.questions()), w.FIT + w.HOLD)
        self.assertEqual(set(w.ARMS), set(w.t.WRITERS))
        for n in w.t.WIDTHS:
            self.assertEqual(jobs[w.job(n).key], w.job(n))
            for key in w.keys(n):
                self.assertEqual(w.t.receipt(key), w.marker(n))
                for prefix in ("state-tool-direct-", "layer-reserve-"):
                    self.assertIn(w.marker(n), jobs[prefix + key].requires)
                for prefix in (
                    "independent-direct-",
                    "independent-deliberating-",
                    "work-repeat-",
                ):
                    self.assertIn(prefix + key, jobs)
