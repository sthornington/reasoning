import unittest
from copy import deepcopy

import dense_width_slot_report as r

e, t = r.e, r.t


class WidthSlot(unittest.TestCase):
    def test_original_mixed_ranks_use_alpha_over_rank(self):
        import torch

        rng = torch.Generator().manual_seed(2026)

        def raw(n):
            return (
                torch.randn(n, 23, generator=rng).half(),
                torch.randn(11, n, generator=rng).half(),
            )

        pairs = [raw(n) for n in (4, 8, 4)]
        prior = deepcopy(pairs)
        features = torch.randn(7, 23, generator=rng)
        for a, b in pairs:
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                x = features.to(dtype)
                desired = (x @ a.to(dtype).T) @ b.to(dtype).T * (8 / len(a))
                torch.testing.assert_close(
                    e.apply_pair(x, (a, b)), desired, rtol=0, atol=0
                )
        for old, current in zip(prior, pairs, strict=True):
            self.assertTrue(
                all(torch.equal(x, y) for x, y in zip(old, current, strict=True))
            )

    def test_correction_recovers_missing_coordinate(self):
        import torch

        rng = torch.Generator().manual_seed(817)
        a = torch.randn(80, 5, generator=rng, dtype=torch.float64)
        key = torch.randn(5, generator=rng, dtype=torch.float64)
        extra = torch.randn(5, generator=rng, dtype=torch.float64)
        target = a @ (key + extra)
        fit, control = e.corrections(a, target, key, (40, 40))
        self.assertAlmostEqual(float(fit.norm()), float(control.norm()), places=6)
        test = torch.randn(64, 5, generator=rng, dtype=torch.float64)
        err = lambda x: float((test @ (x - extra)).square().mean())
        self.assertLess(err(fit), 0.01 * err(control))
        self.assertLess(err(fit), 0.01 * err(torch.zeros_like(fit)))
        with self.assertRaises(ValueError):
            e.corrections(a, target, key, (40,))
        with self.assertRaises(ValueError):
            e.corrections(a, target, target[:5], (79, 1))
        with self.assertRaises(ValueError):
            e.corrections(a, a @ key, key, (40, 40))

    def test_cross_width_export_constraints(self):
        import torch

        rng = torch.Generator().manual_seed(997)

        def draw(*shape):
            return torch.randn(*shape, generator=rng)

        donor = draw(4, 23).half(), draw(11, 4).half()
        keep = list(range(0, 23, 2))
        cut = draw(4, len(keep)).half(), draw(11, 4).half()
        cut[0][-1].zero_()
        x = draw(768, len(keep))
        target = e.signal(x, draw(len(keep)))
        files = e.candidates(cut, donor, keep, x, target)
        e.verify_vectors(files, donor, keep)
        for name in (e.COPY, e.FIT, e.ROLL):
            self.assertTrue(torch.equal(files[name][1][:, -1], donor[1][:, -1]))
            self.assertTrue(torch.equal(files[name][0][:-1], cut[0][:-1]))
        files[e.FIT][0][1, 2] += 1
        with self.assertRaises(ValueError):
            e.verify_vectors(files, donor, keep)
        with self.assertRaises(ValueError):
            e.candidates(cut, donor, keep[::-1], x, target)

    def test_metrics_and_tables(self):
        counts = {key: {arm: [5, 9, 6, 1] for arm in e.ARMS} for key in e.w.SPLITS}
        rows = r.openings(e.s.LOCAL, counts, counts)
        self.assertEqual(len(rows), 20)
        self.assertEqual({x.count("|") for x in rows}, {13})
        for bad in ([5, 9, 6, 4], [2, 0, 1, 2], [5, 9, 4, -1], [0, 0, 65, 0]):
            other = deepcopy(counts)
            other["end"] = {arm: bad for arm in e.ARMS}
            with self.assertRaises(ValueError):
                t.validate_counts(other)
        self.assertEqual(
            r.compare({1, 2, 3, 4}, {1, 2, 4}, {1, 3}, {2, 3, 5}),
            [3, 4, 2, 2, 1, 1, 2, 1, 2],
        )

    def test_deployments(self):
        tasks = list(t.jobs())
        self.assertEqual(len(tasks), 29)
        self.assertEqual(len({j.marker for j in tasks}), len(tasks))
        self.assertEqual(len({j.key for j in tasks}), len(tasks))
        for k in e.WIDTHS:
            jobs = {job.marker: job for job in tasks}
            self.assertIn(e.result(k), jobs[t.first(k)].requires)
            reset = t.marker(k, t.RESET, t.TOOLS)
            for a in e.ARMS:
                self.assertIn(t.marker(k, a, t.TOOLS), jobs[reset].requires)
                self.assertIn(reset, jobs[t.marker(k, a, t.BROAD)].requires)
        self.assertIn(t.u.FIRST, jobs[t.marker(e.s.WIDE, t.u.m.NEW, t.RULES)].requires)
        with self.assertRaises(ValueError):
            t.marker(e.s.CONDITIONAL, e.FIT, t.RULES)
        with self.assertRaises(ValueError):
            t.marker(e.s.LOCAL, t.RESET, t.BROAD)
        with self.assertRaises(ValueError):
            e.folder(e.s.WIDE)
