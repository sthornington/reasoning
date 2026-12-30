from contextlib import contextmanager
from unittest import TestCase
from unittest.mock import patch

import dense_sensitivity as d


class Sensitivity(TestCase):
    def test_balancing(self):
        import torch

        values = {k: torch.eye(4) * int(k in d.rank.NATIVE) for k in d.rank.SKILLS}
        self.assertTrue(torch.equal(d.balanced(values), torch.eye(4) * 0.5))
        with self.assertRaises(ValueError):
            d.balanced({})
        score = d.mean_logp(torch.tensor([1.0, 5.0, 5.0]), torch.tensor([0, 1, 1]), 2)
        self.assertEqual(score, -3)
        with self.assertRaises(ValueError):
            d.mean_logp(torch.tensor([1.0, 5.0]), torch.tensor([0, 2]), 3)

    def test_signed_integral_matches_known_log_probability(self):
        import torch

        batch = (
            torch.tensor([[1]]),
            (torch.tensor([0]), torch.tensor([0]), torch.tensor([0])),
        )
        batches = {k: batch for k in d.rank.SKILLS}
        factors = []

        @contextmanager
        def attach(engine, sites, params):
            factors.extend(params)
            yield
            factors.clear()

        def forward(engine, batch):
            left, right = factors[0]
            y = (right @ left)[0, 0] * 0.2
            return torch.stack([y, -y]).reshape(1, 2)

        with (
            patch.object(d.q.fit, "attach", attach),
            patch.object(d.q, "forward", forward),
            patch.object(d.rank, "SITES", [0]),
        ):
            out = d.integrate(None, batches, [(torch.eye(4), torch.eye(4))])
        true = torch.log_softmax(torch.tensor([0.2, -0.2]), dim=0)[0] + torch.log(
            torch.tensor(2.0)
        )
        self.assertAlmostEqual(float(out[0].trace()), float(true), places=6)
        self.assertEqual(out[0, 1:].abs().sum(), 0)
        self.assertGreater(out[0, 0, 0], 0)

    def test_scaled_projection_and_control(self):
        import torch

        gen = torch.Generator().manual_seed(617)
        a, b = [torch.randn(s, generator=gen).half() for s in [(4, 49), (44, 4)]]
        basis, w = d.rank.thin(a, b)
        axes = torch.eye(4, dtype=torch.float64)
        z = {d.SORT: axes[:, 2:], d.OTHER: axes[:, :2], d.ENERGY: axes[:, 1:3]}
        pairs, _, _ = d.fit_layer(basis, w, z, (-1, 1))
        d.validate_product(d.check_product(pairs, (a, b), False))
        mixed = {k: d.extend(x, (a, b)) for k, x in pairs.items()}
        entry = d.check_product(mixed, (a, b), True)
        d.validate_product(entry)
        for k, (x, y) in mixed.items():
            original = (
                2 * pairs[k][1].double() @ pairs[k][0].double()
                + b.double() @ a.double()
            )
            self.assertLess(
                (4 / 6 * y.double() @ x.double() - original).norm() / original.norm(),
                0.001,
            )
        entry["shares"][d.MATCH] *= 0.95
        with self.assertRaises(ValueError):
            d.validate_product(entry)

    def test_reject_invalid_effect(self):
        import torch

        for bad in [torch.ones(2, 4), torch.full((2, 4, 4), float("nan"))]:
            with self.assertRaises(ValueError):
                d.symmetrize(bad)

    def test_each_export_is_run_in_both_modes_and_reopened(self):
        import dense_sensitivity_trial as t

        seen = set()
        for mode in (t.v.TOOLS, t.v.THINK):
            trials = list(t.study.jobs(mode))
            self.assertEqual(len(trials), 15)
            for test in trials:
                self.assertNotIn(test.marker, seen)
                k, arm, m = test.command[-3:]
                self.assertEqual(mode, m)
                self.assertEqual(t.study.marker(k, arm, mode), test.marker)
                self.assertIn(t.reference(k, mode), test.requires)
                if arm == t.RESET:
                    self.assertIn(t.study.marker(k, t.ORDER[-2], mode), test.requires)
                if mode == t.v.THINK:
                    replay = t.study.marker(k, t.RESET, t.v.TOOLS)
                    self.assertIn(replay, test.requires)
                    self.assertIn(replay, seen)
                seen.add(test.marker)
            self.assertEqual(sum(test.command[-2] == t.RESET for test in trials), 3)

    def test_draws_and_independent_controls(self):
        import dense_sensitivity_trial as t

        for k in t.LAYOUTS:
            paths = {t.adapter(k, arm) for arm in t.ORDER}
            self.assertEqual(len(paths), len(t.ORDER))
            self.assertIn(
                t.c.TOOL if k == d.WIDE else d.s.adapter(k, d.s.SHARED), paths
            )
            self.assertLess(
                d.nparams(k),
                d.p.PARENT_ADAPTER if k == d.WIDE else d.f.COUNT + d.s.EXTRA,
            )
        with self.assertRaises(ValueError):
            t.study.marker("fake", t.RESET, t.v.TOOLS)

    def test_lost_searches_are_counted_once(self):
        from dense_sensitivity_report import lost_steps

        stages = {1: "source", 2: "success", 3: "verdict", 4: "format", 5: "extra"}
        self.assertEqual(
            lost_steps({1, 2, 3, 5}, {2}, stages), [3, 1, 0, 0, 0, 0, 1, 0, 0, 1]
        )
        with self.assertRaises(ValueError):
            lost_steps({1, 2}, set(), stages)
