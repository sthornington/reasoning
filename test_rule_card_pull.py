"""Check the adapter repair against an independent ridge fit and fixed controls."""

from unittest import TestCase, skipIf

import rule_card_pull as p

try:
    import torch
except ImportError:
    torch = None


class Pull(TestCase):
    def test_margin_subset_is_selected_before_the_edit(self):
        import rule_card_pull_report as r

        base = {k: [[1, -2, 0] for _ in range(48)] for k in p.e.PANELS}
        changed = {k: [[1, -2, 0] for _ in range(48)] for k in p.e.PANELS}
        for k in p.e.PANELS:
            base[k][1] = [-1, 1, 1]
            changed[k][3] = [2, -3, 0]
            changed[k][5] = [-1, 1, 1]
            changed[k][7] = [1, -1, 0]
        self.assertEqual(
            r.gaps(base, changed, True), [4, "-2.0000", "-3.0000", 0, 4, 0]
        )
        self.assertEqual(
            r.gaps(base, changed, False), [48, "-2.0000", "-2.0000", 4, 4, 40]
        )

    @skipIf(torch is None, "requires torch")
    def test_target_difference_and_protected_positions(self):
        rng = torch.Generator().manual_seed(313)
        x = torch.randn(440, 12, generator=rng)
        a = torch.randn(4, 12, generator=rng)
        y = p.targets(x, a)
        self.assertEqual(tuple(y.shape), (440, 3, 4))
        for i in range(len(x)):
            if i >= 48 or i % 4 != 3:
                self.assertFalse(y[i].any())
                continue
            torch.testing.assert_close(y[i, 0], a @ (x[i - 2] - x[i]))
            torch.testing.assert_close(y[i, 0], -y[i, 2])
            torch.testing.assert_close(y[i, 1], y[(i + 8) % 48, 0])
        self.assertRaises(ValueError, p.targets, x[:44], a)

    @skipIf(torch is None, "requires torch")
    def test_dual_matches_primal_and_rounded_statistics(self):
        rng = torch.Generator().manual_seed(292)
        x = torch.randn(66, 16, generator=rng).half()
        a = torch.randn(4, 16, generator=rng).half()
        y = p.targets(x, a).double()
        v = x.double()
        gram = v.T @ v
        gram.diagonal().add_(p.c.RIDGE * v.square().sum() / len(x))
        for i, (new, stats) in enumerate(p.fit(x, a)):
            change = torch.linalg.solve(gram, v.T @ y[:, i])
            self.assertTrue(torch.equal(new, (a.double() + change.T).half()))
            err = (v @ (new.double() - a.double()).T - y[:, i]).square()
            scale = y[:, i].square().sum()
            self.assertAlmostEqual(stats[0], float(scale.sqrt()))
            self.assertAlmostEqual(stats[1], float(err[:48].sum() / scale))
            self.assertAlmostEqual(stats[2], float(err[48:].sum() / scale))
        self.assertRaises(ValueError, p.fit, x * 0, a)

    def test_separate_deployments(self):
        import rule_anchor_trial as t
        import rule_product_alone as a
        import rule_transfer_work as w

        self.assertEqual(p.config()["guard"], 392)
        for arm, job in zip(p.ARMS, a.jobs(p.ARMS), strict=True):
            self.assertEqual(t.family(arm), (p, p.reset))
            self.assertIn(p.DONE, job.requires)
            self.assertIn(t.marker(arm, "direct"), w.job(arm).requires)
            self.assertEqual(w.files(arm), (p.model(arm), p.path(arm)))
