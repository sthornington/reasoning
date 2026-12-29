"""Check paired arithmetic, causal derivatives, group exchange and donor alignment."""

from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_balance_path as r
import rule_balance_path_report as report

try:
    import torch
except ImportError:
    torch = None


class Calculation(TestCase):
    def test_histories(self):
        used = r.reserved()
        self.assertEqual(len(r.histories()), 2 * r.N)
        for start in range(0, len(r.histories()), r.N):
            flips = dict.fromkeys(r.STAGES, 0)
            for h in r.histories()[start : start + r.N]:
                a, c, _earlier, _last = h
                for j in range(2):
                    key = tuple(sorted((a, c + j)))
                    self.assertNotIn(key, used)
                    used.add(key)
                for k in r.STAGES:
                    x, y = [r.problem(h, k, j) for j in range(2)]
                    for t, u in zip(x[:2], y[:2], strict=True):
                        self.assertEqual(
                            [
                                ord(b) - ord(a)
                                for a, b in zip(t, u, strict=True)
                                if a != b
                            ],
                            [1],
                        )
                    self.assertEqual(len(x[2]), len(y[2]))
                    self.assertEqual(
                        int(y[2]) - int(x[2]), {"product": a, "sum": 1, "finish": -1}[k]
                    )
                    flips[k] += x[2][:-1] != y[2][:-1]
            self.assertEqual(
                flips, {"product": r.N, "sum": r.N // 2, "finish": r.N // 2}
            )

    def test_rotated_targets_keep_each_stage(self):
        base = {k: [[0, False]] * (2 * r.N) for k in r.STAGES}
        wide = {
            k: [[i * 100 + j, True] for j in range(2 * r.N)]
            for i, k in enumerate(r.STAGES)
        }
        target = r.targets(wide, base, False)
        rotated = r.targets(wide, base, True)
        for i, k in enumerate(r.STAGES):
            start = i * 2 * r.N
            chunk = target[start : start + 2 * r.N]
            self.assertEqual(chunk[:2], [100 * i + 0.5] * 2)
            self.assertEqual(rotated[start : start + 2 * r.N], chunk[2:] + chunk[:2])
            self.assertEqual(
                report.contrast_scores(base, wide, wide, k),
                [r.N, r.N, 0, r.N, 0, "0.0000"],
            )
        # Duplicating a site cannot multiply the independent sample size.
        deltas = report.error_deltas(wide, [(wide, base)] * 4)
        self.assertEqual(deltas, [-100.5 - 2 * j for j in range(r.N)])
        self.assertEqual(report.interval(deltas), report.interval(deltas))
        self.assertEqual(report.interval([0] * r.N), (0, 0, 0))
        self.assertRaises(ValueError, report.interval, deltas * 4)
        wide["finish"][0][0] = float("nan")
        self.assertRaises(ValueError, r.targets, wide, base, False)

    def test_swaps_preserve_width_and_padding(self):
        original = [[1, 4], [2, 4], []]
        signals = {
            "0": [[0, 3, 1, 5, 9], [0, 3, 1, 5, 9]],
            "1": [[5, 6, 1, 0, 9], [5, 6, 1, 0, 9]],
        }
        with patch.object(r.b.cut, "COUNT", 5):
            moves = r.greedy(original, signals, [4, 4], 2)
            self.assertEqual(moves, [[0, 1, 0], [1, 2, 3]])
            self.assertEqual(r.exchange(original, moves), [[0, 4], [3, 4], []])
            self.assertEqual(original, [[1, 4], [2, 4], []])
            for bad in ([[1, 4, 1]], [[0, 1, 1]], [[0, 1, 5]], moves * 2):
                self.assertRaises(ValueError, r.exchange, original, bad)
            self.assertRaises(ValueError, r.greedy, original, signals, [4], 2)

    @skipIf(torch is None, "requires torch")
    def test_every_position_and_rank_update(self):
        rng = torch.Generator().manual_seed(114)

        def tensor(*shape):
            return torch.randn(*shape, generator=rng)

        x = tensor(4, 3, 3)
        labels = torch.tensor([1, 0, 0, 2])
        batch = (x, (torch.arange(4), torch.tensor([1, 1, 2, 2]), labels))
        gate, up, down = tensor(6, 3), tensor(6, 3), tensor(3, 6)
        adapter = tensor(2, 6), tensor(3, 2)
        wide = ((gate, up, down), adapter)
        small = r.b.slice_layer(*wide, [1], 2)

        class Layer(torch.nn.Module):
            act_fn = torch.nn.SiLU()

            def forward(self, x):
                return r.mix.patch(small)(self, (x,), torch.zeros_like(x))

        layer = Layer()
        body = SimpleNamespace(layers=[SimpleNamespace(mlp=layer)])

        def readout(v):
            return v.cumsum(1)[batch[1][0], batch[1][1]]

        with (
            torch.no_grad(),
            patch.object(r.q.core, "backbone_of", return_value=body),
            patch.object(
                r.q, "forward", side_effect=lambda engine, b: readout(layer(b[0]))
            ),
            patch.object(r.b.cut, "BLOCK", 2),
        ):
            before = layer(x)
            prev = r.signal(readout(before), labels)
            scores, details = r.gradient(None, batch, [{0: wide}], [0])
            self.assertEqual(scores, r.response(readout(before), labels))
            for j in range(3):
                removed = [] if j == 1 else sorted([1, j])
                choice = r.b.slice_layer(*wide, removed, 2)
                updated = r.patch(choice, False)(layer, (x,), before)
                donor = r.patch(choice, True)(layer, (x,), before)
                torch.testing.assert_close(
                    donor, before + (updated - before)[[1, 0, 3, 2]]
                )
                delta = r.signal(readout(updated), labels) - prev
                torch.testing.assert_close(
                    torch.tensor(details["0"])[:, j],
                    delta * (1 if j == 1 else -1),
                    atol=3e-5,
                    rtol=1e-5,
                )
            self.assertRaises(
                ValueError, r.signal, readout(before), torch.tensor([0, 0, 1, 2])
            )

    def test_deployment(self):
        import rule_balance_parts as p
        import rule_transfer_work as w

        jobs = {j.marker: j for j in p.jobs()}
        for k in r.ARMS:
            self.assertIn(r.DONE, jobs[p.marker(k)].requires)
            self.assertEqual(p.t.family(k), (r, r.reset))
            self.assertEqual(w.COMPARE[k], r.CONTROLS[k])
