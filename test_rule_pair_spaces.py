from unittest import TestCase, skipIf

import rule_pair_spaces as a
import rule_pair_spaces_report as report

try:
    import torch
except ImportError:
    torch = None


class Spaces(TestCase):
    def test_refit_queue(self):
        import campaign
        import rule_cold_finish as finish
        import rule_cold_room as cold
        import rule_transfer_work as w

        jobs = list(campaign.sequence_jobs())
        # The earlier teacher and replay studies run outside this subqueue.
        replay = w.work.job("repeat")
        external = {replay.marker, *replay.requires}
        for trial in (
            cold.prepare_job(),
            *(cold.job(role) for role in cold.ROLES),
            *(finish.job(role) for role in finish.ARMS),
            *(w.job(role) for role in (a.p.PARENT, *a.p.ARMS, *a.ARMS)),
        ):
            indices = [i for i, j in enumerate(jobs) if j.marker == trial.marker]
            self.assertEqual(len(indices), 1)
            prior = {j.marker for j in jobs[: indices[0]]}
            self.assertFalse(set(trial.requires) - prior - external)

    def test_registry(self):
        import rule_anchor_trial as t
        import rule_product_alone as p
        import rule_transfer_work as w

        for k in a.ARMS:
            self.assertEqual(t.family(k), (a, a.reset))
            self.assertEqual(p.d.study(k), a)
            self.assertEqual(w.files(k), (a.model(k), a.path(k)))
            self.assertIn(a.DONE, t.job(k, "direct").requires)
        self.assertEqual(a.job().requires, (a.p.DONE,))

    def test_missing_verdict(self):
        rows = [
            [2, -3, True, True, False, False],
            [-1, 2, False, False, True, True],
        ] * 6
        doc = {k: dict.fromkeys(a.ROUTES, rows) for k in a.PANELS}
        a.validate_probe(doc)
        self.assertEqual(
            report.totals(rows), [6, 6, 6, 6, 6, "+0.5000", "-0.5000", "+1.0000"]
        )
        rows[0][4] = True
        self.assertRaises(ValueError, a.validate_probe, doc)

    @skipIf(torch is None, "requires torch")
    def test_gauge_invariance_and_energy(self):
        torch.manual_seed(4089)
        start = (
            torch.randn(3, 14, dtype=torch.double),
            torch.randn(11, 3, dtype=torch.double),
        )
        fit = tuple(x + torch.randn_like(x) * 0.25 for x in start)
        change = torch.randn(3, 3, dtype=torch.double) + 3 * torch.eye(3)

        def rebase(pair):
            x, y = pair
            return change @ x, y @ torch.linalg.inv(change)

        before = a.pieces(start, fit)
        for edits in [a.pieces(rebase(start), fit), a.pieces(start, rebase(fit))]:
            for (x, y), (u, v) in zip(before, edits, strict=True):
                self.assertTrue(torch.allclose(y @ x, v @ u))
        x, y = start
        u, v = fit
        left = torch.linalg.pinv(x) @ x
        right = y @ torch.linalg.pinv(y)
        for (r, s), expected in zip(
            before,
            [
                v @ u @ left,
                right @ v @ u,
                right @ v @ u @ left,
                v @ u @ (2 * left - torch.eye(14)),
            ],
            strict=True,
        ):
            self.assertTrue(torch.allclose(s @ r, expected))
        _, row = a.edit(start, fit)
        self.assertAlmostEqual(sum(row[:4]), 1)
        self.assertAlmostEqual(row[7], 1, delta=0.001)
        self.assertRaises(ValueError, a.project, x, torch.zeros_like(x))

    @skipIf(torch is None, "requires torch")
    def test_exchange_preserves_recipients(self):
        z = torch.arange(12).reshape(2, 3, 2).float()
        old = (torch.eye(2), torch.eye(2))
        new = (torch.eye(2), torch.eye(2) * 4)
        index = (torch.tensor([0, 1]), torch.tensor([1, 2]))

        def apply(k):
            return a.substitute(old, new, index, k)(None, [z], z.clone())

        first = apply("earlier")
        last = apply("last")
        self.assertTrue(torch.equal(first + last, z * 12))
        self.assertTrue(torch.equal(first[index], 3 * z[index]))
        self.assertTrue(torch.equal(last[index], 9 * z[index]))
        swapped = apply("exchange")
        self.assertTrue(
            torch.equal(swapped[index], 3 * z[index] + 6 * z[index].flip(0))
        )
        self.assertTrue(torch.equal(swapped[:, 0], 3 * z[:, 0]))
        self.assertRaises(ValueError, apply, "bad")

    @skipIf(torch is None, "requires torch")
    def test_other_token_can_win(self):
        logits = torch.zeros((2, 57446))
        logits[0, 31] = 8
        logits[0, 1488] = 4
        logits[1, 57445] = 3
        self.assertEqual(
            a.outcome(logits, torch.tensor([1488, 57445])),
            [[4.0, -3.0, False, True, False, False]],
        )
