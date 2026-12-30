import unittest
from io import BytesIO

import dense_quiet_trial as t

q, a, f = t.fit.q, t.a, t.fit


class Quiet(unittest.TestCase):
    def test_captures(self):
        records = [bytes([j % 251, j % 239]) for j in range(768)]
        clean = b"".join(records + records[::64])
        ref = bytes(r[1] for r in records[512:])
        hidden, states = BytesIO(), BytesIO()
        a.split(BytesIO(clean), hidden, states, BytesIO(ref), 1, 1)
        self.assertEqual(hidden.getvalue(), clean[:1536:2])
        self.assertEqual(states.getvalue()[512:], ref)
        for data, prior in [
            (clean[:-1], ref),
            (clean + b"x", ref),
            (clean[:-1] + b"x", ref),
            (clean, ref[::-1]),
        ]:
            with self.assertRaises(ValueError):
                a.split(BytesIO(data), BytesIO(), BytesIO(), BytesIO(prior), 1, 1)

    def test_schedule(self):
        tools = list(t.study.jobs(t.v.TOOLS))
        think = list(t.study.jobs(t.v.THINK))
        self.assertEqual(len(tools), 15)
        self.assertEqual(len({j.marker for j in tools + think}), 30)
        for k in a.LAYOUTS:
            reset = t.study.marker(k, t.st.RESET, t.v.TOOLS)
            self.assertEqual(t.adapter(k, t.st.RESET), a.adapter(k))
            self.assertEqual(sum(reset in job.requires for job in think), 5)
            self.assertIn(
                f.marker(k), next(j.requires for j in tools if j.marker == reset)
            )
            self.assertEqual(f.count(k), 737280 if k == a.WIDE else 609280)

    def test_first_loss(self):
        import dense_quiet_report as report

        stages = dict(enumerate(report.pairs.audit.CODES))
        start = set(stages)
        current = {2, 9}
        gold = start - {6}
        self.assertEqual(
            report.lost_steps(start, current, gold, stages), [7, 3, 1, 1, 0, 1, 1]
        )
        with self.assertRaises(ValueError):
            report.lost_steps(start, set(), gold, stages)

    def test_roles(self):
        labels = q.roles(512)
        mixed = q.roles(512, True)
        self.assertEqual(labels, [False] * 384 + [True] * 128)
        self.assertEqual(mixed, q.roles(512, True))
        self.assertNotEqual(mixed, labels)
        self.assertEqual(sorted(mixed), labels)
        with self.assertRaises(ValueError):
            q.roles(768)

    def test_normalization(self):
        import torch

        for n in (256, 512):
            for labels in (q.roles(n), q.roles(n, True)):
                w = q.weights(6, labels, torch.zeros(1)).square()
                self.assertAlmostEqual(float(w[:, labels].sum()) / n, 0.5, places=5)
                self.assertAlmostEqual(float(w[0].sum()) / n, 0.5, places=5)
                self.assertAlmostEqual(float(w.sum()) / n, 1, places=5)

    def test_rank_and_conditioning(self):
        import torch

        x = torch.randn((32, 8), generator=torch.Generator().manual_seed(99)).repeat(
            3, 1
        )
        x[:, 0] *= 30
        d = x.roll(1, 0)
        for rank in (4, 8):
            rows = q.solve(x, d[:, :rank])
            a = x.double()
            g = a.T @ a
            expected = torch.linalg.solve(
                g + torch.eye(8, dtype=a.dtype) * q.RIDGE * g.trace() / len(x),
                a.T @ d[:, :rank].double(),
            )
            torch.testing.assert_close(rows, expected.T.float())
        with self.assertRaises(ValueError):
            q.solve(0 * x, d)

    def test_two_paths_and_holdout(self):
        import torch

        bare = torch.zeros(1, 768, 4)
        bare[:, :, 0] = 1
        active = bare.roll(1, 2)
        prior = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, -1.0, 0.0, 0.0]])
        output = torch.tensor([[2.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
        rows, (_, ratio) = q.learn(bare, active, prior, output)
        self.assertLess(abs(ratio - 1), 1e-3)
        self.assertEqual(set(rows), set(q.ARMS))
        errors = q.checks(bare, active, prior, output, rows)
        self.assertLess(sum(errors[q.DUAL]), 0.001)
        for key in q.ARMS[1:]:
            self.assertGreater(sum(errors[key]), 0.1)
        bare[:, 512:] *= 3
        active[:, 512:] *= -2
        again, _ = q.learn(bare, active, prior, output)
        for key in q.ARMS:
            self.assertTrue(torch.equal(rows[key], again[key]))
        with self.assertRaises(ValueError):
            q.fit(active, prior)
