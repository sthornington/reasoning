"""Verify the same amount of weight change can have a different effect."""

import copy
import unittest

import torch

import campaign
import rule_match as m


class Match(unittest.TestCase):
    def test_controls_and_earlier_reasoning_panels_are_scheduled_once(self):
        keys = [v.key for v in campaign.plan()]
        for k in m.r.ALL:
            probes = [
                prefix + k
                for prefix in (
                    "rule-switch-eval-",
                    "layer-reserve-",
                    "work-repeat-",
                    "state-tool-deliberating-",
                    "independent-deliberating-",
                )
            ]
            self.assertTrue(all(keys.count(q) == 1 for q in probes))
            indices = list(map(keys.index, probes))
            self.assertEqual(indices, sorted(indices))
        first_gate = keys.index("rule-switch-eval-track-24-gatedone")
        for k in (m.p.PARENT, m.COMMAND, m.FLIP, m.p.split.KEEP, m.p.split.SVD):
            self.assertLess(keys.index("layer-reserve-" + k), first_gate)

    def test_changed_gradients_cannot_replace_frozen_reference(self):
        gen = torch.Generator().manual_seed(95)

        def rand(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.double)

        pair = rand(8, 43), rand(23, 8)
        xy = m.p.basis(pair)
        frozen = m.p.project(pair, xy, rand(2, 8, 8))[0][m.p.SEARCH]
        params, stats = m.matched(pair, xy, rand(2, 8, 8), rand(2, 8, 8), frozen)
        m.check_stats(stats)
        self.assertFalse(stats[m.p.SEARCH]["identical"])
        self.assertGreater(stats[m.p.SEARCH]["rerun_error"], 0.01)
        self.assertIs(params[m.p.SEARCH], frozen)
        original = pair[1] @ pair[0]
        ref = frozen[1].double() @ frozen[0].double()
        expected = float(((original - ref).norm() / original.norm()).square())
        self.assertAlmostEqual(stats[m.MIRROR]["removed"], expected, places=10)
        singular = torch.linalg.eigh(xy[1] @ xy[1].T).eigenvectors
        _, _, _, (a, b) = m.reflect_file(frozen, xy, singular)
        torch.testing.assert_close(
            torch.linalg.svdvals(b @ a), torch.linalg.svdvals(ref)
        )

    def test_energy_invariance_and_different_directions(self):
        generator = torch.Generator().manual_seed(103)
        for _ in range(10):
            a, b = (
                torch.randn(8, 29, generator=generator).double(),
                torch.randn(16, 8, generator=generator).double(),
            )
            x, y = torch.randn(2, 2, 8, 8, generator=generator).double()
            params, stats = m.matched((a, b), m.p.basis((a, b)), x, y)
            m.check_stats(stats)
            delta = b @ a
            for key, (u, v) in params.items():
                error = (delta - v.double() @ u.double()).norm() / delta.norm()
                self.assertAlmostEqual(
                    stats[key]["rounded_removed"], float(error.square()), places=11
                )
            for k, c in [(m.p.SEARCH, m.MIRROR), (m.COMMAND, m.FLIP)]:
                self.assertAlmostEqual(
                    stats[k]["removed"], stats[c]["removed"], places=11
                )
                self.assertLess(stats[c]["overlap"], 1)
            altered = copy.deepcopy(stats)
            altered[m.MIRROR]["removed"] += 0.001
            self.assertRaises(ValueError, m.check_stats, altered)
            bad = copy.deepcopy(stats)
            bad[m.COMMAND]["likelihood"][1] = -1e6
            self.assertRaises(ValueError, m.check_stats, bad)

    def test_reflection_minimizes_overlap_up_to_global_sign(self):
        eye = torch.eye(8, dtype=torch.double)
        vector = torch.zeros(8, dtype=torch.double)
        vector[:2] = torch.tensor([0.8, 0.6], dtype=torch.double)
        rotation = eye.clone()
        rotation[:, 0] = vector
        rotation[:2, 1] = torch.tensor([-0.6, 0.8], dtype=torch.double)
        (u, j), cos = m.mirror((rotation, 0), eye)
        self.assertAlmostEqual(cos, 0.28)
        torch.testing.assert_close(vector.abs(), u[:, j].abs())

    def test_probability_is_mean_per_example(self):
        z = torch.tensor([[2.0, -1.0], [-1.0, 3.0], [0.0, 0.0]])
        y = torch.tensor([0, 1, 0])
        values = m.log_probs(z, y, [1, 2])
        actual = z.log_softmax(-1)
        torch.testing.assert_close(
            values, torch.stack([actual[0, 0], (actual[1, 1] + actual[2, 0]) / 2])
        )

    def test_queue_starts_from_verified_projection(self):
        runs = list(campaign.plan())
        trial = m.job()
        self.assertIn(m.p.DONE, trial.requires)
        self.assertNotIn(m.r.marker("teacher"), trial.requires)
        self.assertLess(runs.index(m.p.job()), runs.index(trial))
        for k in m.r.MATCH:
            copies = [item for item in runs if item.key.endswith("-" + k)]
            self.assertEqual(len(copies), 11 if k in (m.COMMAND, m.FLIP) else 10)
            self.assertGreater(runs.index(copies[0]), runs.index(trial))
            self.assertIn(trial.marker, copies[0].requires)
            self.assertEqual(trial.marker, m.f.marker(k))
            replay = next(t for t in copies if t.key.startswith("command-starts"))
            self.assertIn(
                next(
                    t.marker for t in copies if t.key.startswith("independent-direct")
                ),
                replay.requires,
            )
