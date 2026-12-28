"""Check group balance, exact activation derivatives and physical file scheduling."""

import copy
import unittest
from types import SimpleNamespace

import torch

import block_trade as z


class Trade(unittest.TestCase):
    def test_strata(self):
        full = (
            torch.zeros((136, 4)),
            (torch.tensor([*range(64), *range(136)]), torch.arange(200) % 4),
        )
        self.assertEqual(sorted(z.split(0)[0] + z.split(1)[0]), list(range(136)))
        self.assertEqual(sorted(z.split(0)[1] + z.split(1)[1]), list(range(200)))
        for fold in (0, 1):
            rows, pts = z.split(fold)
            self.assertTrue(all((j ^ 1) in rows for j in rows))
            tools = [
                {(j - 64) % 24 for j in rows if 64 + 24 * i <= j < 88 + 24 * i}
                for i in range(3)
            ]
            self.assertEqual(tools, [tools[0]] * 3)
            seen = []
            for (_, (_, positions)), ids in z.batches(full, fold):
                self.assertEqual(positions.tolist(), [pts[i] % 4 for i in ids])
                seen.extend(ids)
            self.assertEqual(sorted(seen), list(range(100)))

    def test_applied_mask(self):
        x = torch.arange(768, dtype=torch.float32) / 768
        gate = torch.tensor([[0.0, 1.0, 0.0]], requires_grad=True)
        down = torch.nn.Linear(768, 2, bias=False)
        down.requires_grad_(False)
        with torch.no_grad():
            down.weight.fill_(1.0)
        layer = SimpleNamespace(mlp=SimpleNamespace(down_proj=down))
        engine = SimpleNamespace(
            model=SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        )
        ref = down(x)
        with self.assertRaisesRegex(ValueError, "exception"), z.apply(engine, gate):
            y = down(x)
            torch.testing.assert_close(y, down.weight[:, 256:512] @ x[256:512])
            y.sum().backward()
            self.assertTrue(torch.allclose(gate.grad[0], 2 * x.view(3, 256).sum(1)))
            raise ValueError("exception")
        self.assertTrue(torch.equal(ref, down(x)))

    def test_exact_linear_gain(self):
        sample = [[1, 3]] * 8
        grads = [[4, -1, 3, -100]] * 8
        moves = z.propose(sample, grads, 0)
        self.assertEqual(moves[0], [-5, 0, 0, 1])
        self.assertEqual(z.exchange(sample, moves), [[0, 3]] * 8)
        self.assertRaises(ValueError, z.exchange, sample, [[None, 0, 0, 3]])
        self.assertRaises(ValueError, z.exchange, sample, moves + moves)

    def test_replay(self):
        initial = [[1, 3]] * 10

        def loss(state):
            return 20 - sum(0 in row for row in state)

        def derivative(state):
            return loss(state), [[1, 0, 0, 0]] * 10

        states, history = z.search(initial, loss, derivative)
        self.assertEqual(z.replay(initial, history)[0], states)
        self.assertEqual(loss(states[0]), 10)
        self.assertTrue(all(loss(initial) >= loss(x) for x in states))
        self.assertEqual(history[-1][0]["chosen"], 0)
        changed = copy.deepcopy(history)
        changed[0][0]["chosen"] = 0
        with self.assertRaises(ValueError):
            z.replay(initial, changed)

    def test_graph(self):
        import campaign
        import gate_trial as g
        import work_repeat as r

        plan = list(campaign.plan())
        pos = {j.marker: i for i, j in enumerate(plan)}
        self.assertEqual(len(pos), len(plan))
        for n in z.t.WIDTHS:
            for teacher in z.TEACHERS:
                task = z.job(n, teacher)
                i = pos[task.marker]
                self.assertEqual(plan[i], task)
                self.assertLess(pos[z.t.marker(n)], i)
                for k in z.keys(n, teacher):
                    self.assertEqual(z.t.receipt(k), task.marker)
                    self.assertLess(i, pos[r.z.marker(k)])
                    self.assertLess(pos[r.z.marker(k)], pos[r.marker(k)])
                    for mode in ("direct", "deliberating"):
                        self.assertLess(i, pos[g.marker(k, mode)])
