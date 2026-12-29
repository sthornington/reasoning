"""Check counterfactual pairing, undo direction, intervention and campaign order."""

import unittest

import torch
import torch.nn.functional as F

import campaign
import capacity_live as live
import channel_phase as p


class Phase(unittest.TestCase):
    def test_swaps_preserve_history_and_answer_inventory(self):
        pairs = list(enumerate(range(14)))
        rev = p.reverse(pairs)
        self.assertEqual([a for a, _ in rev], list(range(14)))
        self.assertEqual(
            [b for _, b in rev], [0, 1, 3, 2, 5, 4, 6, 7, 8, 10, 9, 12, 11, 13]
        )
        self.assertEqual(p.reverse(rev), pairs)
        self.assertRaises(ValueError, p.reverse, pairs[:-1])

    def test_positive_loss_derivative_means_undo(self):
        delta = torch.tensor([-1.0, 1.0, 3.0, 3.0, -1.0, -1.0, 3.0, -3.0, 9.0])
        g = torch.arange(len(delta)).float()
        picked, stats = p.choose(delta, (g, -g), 2)
        self.assertEqual(picked["paired"].tolist(), [1, 6])
        self.assertEqual(picked["reverse"].tolist(), [5, 7])
        self.assertEqual(stats["effect"]["paired"], 19)
        for k, indices in picked.items():
            self.assertEqual(delta[indices].abs().tolist(), [1, 3])
            self.assertEqual(
                indices.tolist(), p.choose(delta, (g, -g), 2)[0][k].tolist()
            )
        for bad in (0.0, float("nan")):
            delta[1] = bad
            self.assertRaises(ValueError, p.choose, delta, (g, -g), 1)

    def test_only_edit_contribution_at_last_prompt_moves(self):
        x = torch.arange(24).float().view(4, 3, 2)
        pos = (torch.arange(4), torch.tensor([0, 2, 1, 1]))
        before = torch.tensor([[1.0, -3.0]])
        after = torch.tensor([[2.0, -1.0]])
        old, new = F.linear(x, before), F.linear(x, after)
        for mask in (0, 1, 2):
            changed = p.transplant(pos, before, mask)(None, (x,), new)
            expected = new.clone()
            expected[pos] = old[pos] + (new - old)[pos][pos[0] ^ mask]
            self.assertTrue(torch.equal(changed, expected))
            self.assertTrue(torch.equal(new, F.linear(x, after)))
        self.assertRaises(ValueError, p.transplant, pos, before, 3)

    def test_opposite_comparisons_stay_together(self):
        pair = ([1.0, -1.0] * 6, [0.0, 0.0] * 6)
        self.assertEqual(p.uncertainty(pair), ["+0.0000", "+0.0000 to +0.0000"])
        self.assertRaises(ValueError, p.uncertainty, ([1] * 6, [1] * 6))

    def test_shared_evidence_excludes_lost_retrievals(self):
        old = {
            "needs_more": {1, 2, 3},
            "next_ok": {1, 2},
            "enough": {1, 2, 5},
            "stop": {1, 2, 5},
            "win": {1, 5},
        }
        new = {
            "needs_more": {1, 3, 4},
            "next_ok": {1, 3, 4},
            "enough": {1, 3, 4, 5},
            "stop": {3, 4, 5},
            "win": {4, 5},
        }
        self.assertEqual(
            p.matched_transitions(old, new), [2, 1, 2, 2, 2, 1, 2, 1, 1, 0]
        )

    def test_panels_follow_preparation(self):
        work = list(campaign.plan())
        self.assertEqual(work.count(p.job()), 1)
        self.assertIn(p.t.DONE, p.job().requires)
        self.assertLess(work.index(p.t.job()), work.index(p.job()))
        self.assertEqual(len(p.m.PHASE), 6)
        for panel in live.PANELS:
            for job in live.jobs(panel, p.m.PHASE):
                self.assertIn(p.DONE, job.requires)
                self.assertEqual(work.count(job), 1)
                self.assertLess(work.index(p.job()), work.index(job))
