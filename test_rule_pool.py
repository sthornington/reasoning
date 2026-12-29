"""Check padding, label symmetry, layer selection and causal signal replacement."""

import unittest

import torch

import campaign
import rule_pool as m


class Pool(unittest.TestCase):
    def test_family_turnover_keeps_related_wordings_together(self):
        for panel, n in m.SIZES.items():
            if panel == "discovery":
                self.assertRaises(ValueError, m.comparison, panel, {})
                continue
            hits = {k: [False] * n for k in m.ARMS}
            hits["Mean"][:4] = [True] * 4
            hits["Last"][-2:] = [True] * 2
            result = m.comparison(panel, hits)
            self.assertEqual(result["Refit"][:5], (2, 0, 2, 1, 0))
            self.assertEqual(result["Last"][:5], (2, 1, 1, 1, 1))

    def test_mean_matches_uniform_attention_without_padding(self):
        x = torch.arange(24).reshape(2, 4, 3).float()
        x[1, 2:] = torch.nan
        y = m.pooled(x, torch.tensor([3, 1]))
        torch.testing.assert_close(y[0], x[0].mean(0))
        torch.testing.assert_close(y[1], x[1, :2].mean(0))

    def test_both_extremes_both_instructions_no_name_filter(self):
        labels = torch.tensor([1, 2, 2, 1])
        request, diff = m.g.targets(labels, torch.ones(4), m.N)
        x = torch.cat([request, diff, -diff], 1)
        self.assertEqual(m.metrics(x, labels), [4, 4, 4, 2])
        x[0, -m.N - 1] = 100
        self.assertEqual(m.metrics(x, labels), [4, 3, 4, 1])
        x[1, 1] = torch.nan
        self.assertRaises(ValueError, m.metrics, x, labels)

    def test_selection_does_not_use_gate_or_later_panels(self):
        def sites():
            return {k: [48, 10, 10, 0] for k in m.SITES}

        scores = sites()
        scores["last-20"] = scores["last-8"] = [0, 4, 6, 2]
        scores["mean-4"] = [0, 12, 12, 0]
        scores["mlp"] = [48, 48, 48, 24]
        data = {
            "selected": {"last": "last-8", "mean": "mean-4"},
            "panels": {"discovery": {"scores": scores}},
        }
        for k, n in m.SIZES.items():
            if k != "discovery":
                data["panels"][k] = {
                    "scores": sites(),
                    "correct": {arm: [False] * n for arm in m.ARMS},
                }
        m.validate(data)
        data["selected"]["last"] = "last-20"
        self.assertRaises(ValueError, m.validate, data)
        data["selected"]["last"] = "last-8"
        data["panels"]["structure"]["correct"]["Refit"][0] = 1
        self.assertRaises(ValueError, m.validate, data)

    def test_actual_hook_changes_only_selected_channels_and_positions(self):
        inputs = torch.zeros(2, 3, 7)
        pos = torch.arange(2), torch.tensor([1, 2])
        cols = [0, 1, 3, 6]
        module = torch.nn.Identity()
        signal = torch.tensor([[5.0, 3.0], [2.0, 6.0]])
        with module.register_forward_hook(m.replace(pos, cols, signal)):
            out = module(inputs)
        expected = torch.zeros_like(inputs)
        expected[0, 1, cols] = torch.tensor([5.0, 3.0, 5.0, 3.0])
        expected[1, 2, cols] = torch.tensor([2.0, 6.0, 2.0, 6.0])
        torch.testing.assert_close(out, expected)
        self.assertFalse(module(inputs).any())

    def test_confirmation_is_excluded_and_job_is_scheduled_after_sources(self):
        self.assertEqual(
            set(m.SIZES), {"discovery", "replication", "structure", "rewrite"}
        )
        self.assertEqual(m.pairs([False, True, True, True]), {1})
        self.assertRaises(ValueError, m.pairs, [True])
        jobs = list(campaign.plan())
        task = m.job()
        self.assertEqual(jobs.count(task), 1)
        for dep in task.requires:
            self.assertIn(dep, [v.marker for v in jobs[: jobs.index(task)]])
