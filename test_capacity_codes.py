"""Check control alignment, signed code moves, exact action losses and rollback."""

import unittest

import torch

import campaign
import capacity_codes as edits
import capacity_live as live
import code_fit as codec
from test_capacity_mix import Body


class DirectCodes(unittest.TestCase):
    def test_donors_agree_on_the_same_example_or_its_inequality_twin(self):
        n = edits.P
        x = torch.arange(3 * n * 8).reshape(3 * n, 2, 4)
        pos = torch.arange(3 * n), torch.arange(3 * n) % 2
        supplied = edits.exchange(pos, "sufficient")(None, None, x)
        opposite = edits.exchange(pos, "control")(None, None, x)
        original = x[pos]
        for result in (supplied, opposite):
            self.assertTrue(torch.equal(result[:n], x[:n]))
            self.assertTrue(
                torch.equal(result[pos[0], 1 - pos[1]], x[pos[0], 1 - pos[1]])
            )
        for i in range(n, 3 * n):
            self.assertTrue(torch.equal(supplied[pos][i], original[i % n]))
            self.assertTrue(torch.equal(opposite[pos][i], original[i ^ 1]))

    def test_signed_packed_levels_preserve_scales_and_reverse_exactly(self):
        with torch.random.fork_rng():
            torch.manual_seed(91)
            raw = torch.randint(0, 256, (4, 220), dtype=torch.uint8)
            raw.view(-1, 110)[:, 108:] = torch.tensor([0, 60], dtype=torch.uint8)
            levels, scale = codec.unpack(raw)
            grad = torch.randn_like(scale)
            selection = edits.directions(levels, scale, grad, 64)
            block = (raw, levels, scale, *selection)
            previous = set()
            for n in edits.COUNTS:
                plus, _ = edits.proposed(block, n)
                minus, _ = edits.proposed(block, n, True)
                self.assertTrue(torch.equal(plus - levels, levels - minus))
                self.assertTrue(torch.all((plus != levels).sum(1) == n))
                moves = set(
                    torch.nonzero((plus != levels).flatten()).flatten().tolist()
                )
                self.assertTrue(previous < moves)
                previous = moves
                self.assertLess(float((grad * scale * (plus - levels)).sum()), 0)
                new = codec.repack(raw, plus)
                restored, steps = codec.unpack(new)
                self.assertTrue(torch.equal(plus, restored))
                self.assertTrue(torch.equal(steps, scale))
                self.assertTrue(
                    torch.equal(new.view(-1, 110)[:, 96:], raw.view(-1, 110)[:, 96:])
                )
            self.assertRaises(ValueError, edits.directions, levels, scale, grad * 0, 2)

    def test_rank_uses_control_and_rolls_back_on_exception(self):
        scan = {
            str(i): {"sufficient": [a], "control": [b]}
            for i, (a, b) in enumerate([(8, 8), (5, 1), (-8, -1), (-1, -1.1), (3, 2)])
        }
        sites = edits.select(scan, [(0, 2), (2, 5)])
        self.assertEqual(sites[edits.CHOSEN], [1, 4])
        self.assertEqual(sites[edits.REVERSE], sites[edits.CHOSEN])
        self.assertEqual(sites[edits.QUIET], [0, 3])
        body = Body(3)
        layer = body.layers[0].mlp.down_proj
        parameter = layer.weight
        with (
            self.assertRaisesRegex(RuntimeError, "forced"),
            edits.apply(body, {0: parameter.detach() + 1}),
        ):
            self.assertFalse(torch.equal(layer.weight, parameter))
            raise RuntimeError("forced")
        self.assertIs(layer.weight, parameter)

    def test_plan_builds_once_before_the_models_are_scored(self):
        jobs = list(campaign.plan())
        build = edits.job()
        self.assertEqual(jobs.count(build), 1)
        self.assertIn(live.marker(edits.BASE, "direct"), build.requires)
        for dep in build.requires:
            self.assertIn(dep, [j.marker for j in jobs[: jobs.index(build)]])
        for mode in live.PANELS:
            for trial in live.jobs(mode, edits.m.LEVELS):
                self.assertEqual(jobs.count(trial), 1)
                self.assertIn(edits.DONE, trial.requires)
                self.assertLess(jobs.index(build), jobs.index(trial))
