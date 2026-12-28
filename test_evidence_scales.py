"""Check the exact conditional, sign and common-shift controls."""

import unittest
from unittest.mock import patch

import torch

import evidence_scales as e


class ScaleResponse(unittest.TestCase):
    def test_assignment_and_clipping(self):
        q = e.targets(128, "cpu")
        self.assertTrue(torch.equal(q[:, 0], -q[:, 1]))
        self.assertTrue(torch.equal(q[:48, 0].reshape(-1, 4).sum(1), torch.zeros(12)))
        self.assertEqual(int(q[:, 2].sum()), -24)
        self.assertEqual(int(q[48:].abs().sum()), 0)
        self.assertRaises(ValueError, e.targets, 47, "cpu")
        dx, pred = e.solve(torch.eye(128))
        torch.testing.assert_close(dx, q * e.pg.BOUND)
        torch.testing.assert_close(dx, pred)
        self.assertRaises(ValueError, e.solve, torch.zeros(48, 10))
        self.assertRaises(ValueError, e.solve, torch.full((128, 128), float("nan")))

    def test_sensitivity_against_direct_differentiation(self):
        from types import SimpleNamespace

        rng = torch.Generator().manual_seed(71)
        proj = torch.nn.Linear(512, 5, bias=False)
        proj.requires_grad_(False)
        fake = [SimpleNamespace(mlp=SimpleNamespace(down_proj=proj))] * 26
        inputs = torch.randn((4, 3, 512), generator=rng)
        loc = (torch.arange(4), torch.tensor([1, 0, 2, 2]))
        base = proj(inputs)

        def predict(_, batch):
            return proj(inputs)[loc]

        def gap(pred):
            return pred[:, 0] - pred[:, 1:].logsumexp(1)

        with (
            patch.object(e.t.core, "layers_of", return_value=fake),
            patch.object(e.writer, "logits", predict),
            patch.object(e, "margin", gap),
            torch.no_grad(),
        ):
            actual = e.sensitivity(None, (inputs, loc), False)
        self.assertFalse(proj._forward_hooks)
        self.assertTrue(torch.equal(proj(inputs), base))
        scale = torch.ones(5, 2, requires_grad=True)

        def forward(z):
            return gap(
                torch.nn.functional.linear(
                    inputs[loc], proj.weight * z.repeat_interleave(256, 1)
                )
            )

        reference = torch.autograd.functional.jacobian(forward, scale)
        torch.testing.assert_close(
            actual, reference.flatten(1), atol=0.00001, rtol=0.00001
        )

    def test_matched_counts(self):
        rows = [[1.0, True], [-0.5, False]] * 24
        self.assertEqual(e.summary(rows), (1, -0.5, 1.5, 24, 0, 24))
        self.assertRaises(ValueError, e.summary, rows[1:])
        self.assertEqual(e.summary([[1, True]] * 48)[-1], 0)

    def test_jobs(self):
        import campaign

        jobs = list(campaign.plan())
        place = {v.key: i for i, v in enumerate(jobs)}
        self.assertEqual(len(jobs), len(place))
        for g in e.ARMS:
            job = e.job(g)
            self.assertIn(e.r.marker(g), job.requires)
            for k in e.keys(g):
                self.assertEqual(e.t.receipt(k), job.marker)
                self.assertEqual(e.teacher_for(e.t.role(k)[1]), g)
                for prefix in ("state-tool-direct-", "layer-reserve-"):
                    i = place[prefix + k]
                    self.assertLess(place[job.key], i)
                    self.assertIn(job.marker, jobs[i].requires)

    def test_forecast(self):
        import evidence_scale_report as report

        for col, expected in zip(e.targets(128, "cpu").T, [2, -2, 0], strict=True):
            self.assertEqual(report.forecast({"forecast": col.tolist()}), [expected, 0])

    def test_reload_single_changed_matrix_against_parent(self):
        from types import SimpleNamespace

        import bit_tensors

        def layer():
            return SimpleNamespace(
                mlp=SimpleNamespace(
                    gate_proj=torch.nn.Linear(3, 4, bias=False),
                    up_proj=torch.nn.Linear(3, 4, bias=False),
                    down_proj=torch.nn.Linear(4, 3, bias=False),
                )
            )

        engine = SimpleNamespace(
            model=SimpleNamespace(model=SimpleNamespace(layers=[layer(), layer()]))
        )
        parent = e.t.core.remember(engine)
        drops = [[0], [3]]
        book = {}
        for i, orig in enumerate(parent):
            for key, m in zip(
                e.t.b.f.o.names(i), e.t.gather(orig, drops[i], 1), strict=True
            ):
                book[key] = SimpleNamespace(name=key, values=m)
        edited = e.t.b.f.o.names(1)[2]
        book[edited].values = book[edited].values + 1
        fake = SimpleNamespace(
            GGUFReader=lambda path: SimpleNamespace(tensors=list(book.values()))
        )
        with (
            patch.object(
                bit_tensors, "decode", side_effect=lambda rec, device: rec.values
            ),
            patch.object(e.t.b, "BLOCK", 1),
        ):
            with e.writer.decoded(engine, fake, "file", drops, True, edited_down=1):
                self.assertTrue(
                    torch.equal(e.t.core.remember(engine)[1][2], book[edited].values)
                )
            with (
                self.assertRaisesRegex(ValueError, "Different stored cut"),
                e.writer.decoded(engine, fake, "file", drops, True),
            ):
                self.fail("Expected an unmodified parent")
            for i, j in ((0, 2), (1, 0), (1, 1)):
                v = book[e.t.b.f.o.names(i)[j]]
                original = v.values
                v.values = original + 1
                with (
                    self.assertRaisesRegex(ValueError, "Different stored cut"),
                    e.writer.decoded(engine, fake, "file", drops, True, edited_down=1),
                ):
                    self.fail("Unexpected collateral change")
                v.values = original
            for a, b in zip(parent, e.t.core.remember(engine), strict=True):
                for x, y in zip(a, b, strict=True):
                    self.assertTrue(torch.equal(x, y))

    def test_exhibit_units(self):
        import evidence_scale_report as report

        base = [[1.0, True]] * 48
        paired = [[4.0, True], [2.0, True], [3.0, True], [1.0, True]] * 12
        self.assertEqual(report.contrast(paired, base), (12, 2.0, 2.0, 2.0))
        self.assertEqual(report.contrast(base, paired), (0, -2.0, -2.0, -2.0))

    def test_positive_common_control(self):
        original = e.targets(128, "cpu")
        raised = e.targets(128, "cpu", raised=True)
        self.assertTrue(torch.equal(raised[:, 0] - raised[:, 1], original[:, 0]))
        self.assertTrue(torch.equal(raised[:, 1], -original[:, 2]))
        self.assertTrue(torch.equal(raised[:48:4, 0], torch.zeros(12)))
        self.assertTrue(torch.equal(raised[3:48:4, 0], 2 * torch.ones(12)))
        self.assertEqual(int(raised[48:].abs().sum()), 0)
        direct, pred = e.solve(torch.eye(128), raised=True)
        self.assertTrue(torch.equal(direct, raised.clamp(max=e.pg.BOUND)))
        self.assertTrue(torch.equal(pred, direct))
        for guide in e.RAISED:
            self.assertEqual(e.job(guide).requires, (e.marker(e.parent(guide)),))
            self.assertIn("--raise-both", e.job(guide).command)
            for key in e.keys(guide):
                self.assertEqual(e.t.receipt(key), e.marker(guide))

    def test_transfer_requires_same_parent_and_codes(self):
        import numpy as np

        a = np.arange(220, dtype=np.uint8).reshape(2, 110)
        b = a.copy()
        b[:, 108:] = 0
        self.assertEqual(e.splice(a, a.copy(), b), (b.tobytes(), 2))
        self.assertRaisesRegex(ValueError, "Different projection", e.splice, a, b, b)
        self.assertRaisesRegex(ValueError, "No scale changes", e.splice, a, a, a)
        b[1, 107] = 0
        self.assertRaisesRegex(ValueError, "codes changed", e.splice, a, a, b)
        self.assertRaisesRegex(
            ValueError, "Different projection", e.splice, a, a, b.flatten()
        )

    def test_transfer_jobs(self):
        import campaign

        plan = list(campaign.plan())
        place = {v.key: i for i, v in enumerate(plan)}
        self.assertEqual(len(plan), len(place))
        for g in e.BORROW:
            other = e.donor(g)
            self.assertNotEqual(other, e.parent(g))
            job = e.job(g)
            self.assertIn("--borrow", job.command)
            self.assertEqual(
                set(job.requires), {e.marker(other), e.marker(e.parent(g))}
            )
            (k,) = e.keys(g)
            self.assertEqual(e.t.receipt(k), job.marker)
            for prefix in (
                "state-tool-direct-",
                "layer-reserve-",
                "independent-direct-",
                "evidence-live-direct-",
            ):
                i = place[prefix + k]
                self.assertLess(place[job.key], i)
                prerequisite = job
                if prefix == "independent-direct-":
                    prerequisite = plan[place["state-tool-direct-" + k]]
                self.assertIn(prerequisite.marker, plan[i].requires)

    def test_similarity_of_realized_edits(self):
        from scale_geometry import similarity

        x = torch.tensor([[1.0, 1.0], [-1.0, 2.0]])
        self.assertAlmostEqual(similarity(x, x * 2), 1.0)
        self.assertAlmostEqual(similarity(x, -x), -1.0)
        self.assertAlmostEqual(similarity(x, torch.tensor([1.0, -1.0, 0.0, 0.0])), 0.0)
        for invalid in (x[:, :1], x * 0, x * float("nan")):
            self.assertRaises(ValueError, similarity, x, invalid)

    def test_same_totals_can_hide_repeated_losses(self):
        from evidence_scale_report import shared

        a, b = {0, 1, 2}, {0, 1, 3}
        x, y = {1, 3, 4}, {1, 2, 4}
        self.assertEqual(shared(a, b, x, y, {0, 1, 2}), [2, 2, 1, 1, 1, 0, 1])
        self.assertEqual(shared(a, b, x, y, {4}), [2, 2, 1, 1, 1, 1, 0])

    def test_calibration_distinguishes_ordering_from_one_threshold(self):
        import evidence_scale_report as r

        groups = list(reversed(range(12)))
        both = [[-1.0, False], [-3.0, False]] * 24
        self.assertEqual(r.threshold_test(both, both, groups), [24, 0, 24, 24, 24])
        separated = [[1.0, True], [0.0, False], [3.0, True], [2.0, True]] * 12
        self.assertEqual(
            r.threshold_test(separated, separated, groups), [24, 12, 12, 12, 12]
        )
        self.assertRaises(ValueError, r.threshold_test, both, both, [1] * 12)
        # A single informative exhibit should be excluded under its alias.
        tied = [[0.0, False], [0.0, False]] * 22
        self.assertEqual(
            r.threshold_test(both[:4] + tied, tied + both[:4], groups), [2, 0, 2, 0, 2]
        )
        self.assertEqual(r.hits([(1, 0), (0, 0), (0, -1)], 0), 1)
