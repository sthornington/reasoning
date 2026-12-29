from unittest import TestCase

import rule_anchor_gain as gain
import rule_anchor_trial as trial


class Norms(TestCase):
    def test_equal_norm_in_both_directions(self):
        import torch

        generator = torch.Generator().manual_seed(212)
        a = torch.randn((4, 40), generator=generator).half()
        b = torch.randn((12, 4), generator=generator).half()
        c = a.clone()
        c[:, :15] = 0
        for x, y in ((a, c), (c, a)):
            (new, out), (base, goal, got) = gain.match((x, b), (y, b))
            self.assertTrue(torch.equal(out, b))
            self.assertAlmostEqual(goal / got, 1, delta=0.001)
            self.assertAlmostEqual(goal, (b.double() @ y.double()).norm().item())
            self.assertLess(
                float(
                    (new.double() - x.double() * (goal / base)).norm()
                    / new.double().norm()
                ),
                0.001,
            )
            self.assertTrue(torch.equal(x == 0, new == 0))
        self.assertRaises(ValueError, gain.match, (a, b), (c, b + 1))
        self.assertRaises(ValueError, gain.match, (a, b), (c * 0, b))

    def test_distinct_files_and_match_validation(self):
        base = {"bytes": 1476960, "predictions": [[40, 3, 1, 1]] * 8}
        parents = {k: {**base, "sha256": k} for k in gain.anchor.ARMS}
        files = {
            k: {**base, "sha256": k, "sizes": [norms] * len(gain.anchor.SITES)}
            for k, norms in zip(gain.ARMS, ([2, 1, 1], [1, 2, 2]), strict=True)
        }
        gain.validate(files, parents)
        files["scaled"]["sizes"][5] = [2, 1, 1.002]
        self.assertRaises(ValueError, gain.validate, files, parents)

    def test_controls_follow_parent_tests_and_restore_separately(self):
        items = list(trial.deployments(gain, trial.GAIN_RESET))
        self.assertEqual(len({item.marker for item in items}), 9)
        for k in gain.ARMS:
            for task in trial.PANELS:
                job = trial.job(k, task)
                self.assertIn(gain.DONE, job.requires)
                for name in ("plain", "after"):
                    self.assertIn(trial.marker(name, task), job.requires)
                if task in trial.live.PANELS:
                    self.assertIn(
                        job.marker, trial.job(trial.GAIN_RESET, task).requires
                    )
                if task == "fresh":
                    self.assertIn(trial.marker(trial.GAIN_RESET, task), job.requires)
