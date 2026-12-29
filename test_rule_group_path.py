"""Check the group objective against explicit removals and interrupted trajectories."""

from itertools import combinations
from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_group_files as f
from rule_group_files import g

try:
    import torch
except ImportError:
    torch = None


class Groups(TestCase):
    def test_prefix_excludes_diverging_tokens(self):
        self.assertEqual(
            g.prefixes(([3], [9, 4, 2]), ([5, 6], [9, 8, 2])),
            [([3, 9], [4]), ([5, 6, 9], [8])],
        )
        self.assertRaises(ValueError, g.prefixes, ([3], [9, 2]), ([5], [9, 2]))

    def test_wrong_masks_rejected(self):
        end = f.b.cut.COUNT - 1
        f.validate_mask([[], [0, end]], [0, 2])
        for v in ([0, 1], [1, 1], [end, 1], [-1, end], [2, end + 1], [end]):
            self.assertRaises(ValueError, f.validate_mask, [v], [2])

    @skipIf(torch is None, "needs torch")
    def test_mask_cost_equals_explicit_residual_change(self):
        rng = torch.Generator().manual_seed(72)
        parts = torch.randn(5, 10, 4, generator=rng, dtype=torch.float64)
        before, target = torch.randn(2, 10, 4, generator=rng, dtype=torch.float64)
        with patch.object(g, "TASKS", {"a": 3, "b": 2}):
            for mode in g.MODES:
                matrix = g.objective(parts, before, target, mode)

                def value(drop, mode=mode):
                    total = 0
                    residual = (
                        before - target if mode != "local" else torch.zeros_like(target)
                    ) - parts[list(drop)].sum(0)
                    for s in g.regions():
                        rot = mode == "rotated"
                        norm, diff = g.scales(target[s], rot)
                        total += float(residual[s].square().sum() / norm)
                        if mode in ("paired", "rotated"):
                            total += float(
                                g.contrast(residual[s], rot).square().sum() / diff
                            )
                    return total / len(g.TASKS)

                for drop in combinations(range(5), 2):
                    self.assertAlmostEqual(
                        f.b.cut.cost(matrix, list(drop)),
                        value(drop) - value(()),
                        places=10,
                    )
            self.assertNotEqual(
                g.contrast(target).tolist(), g.contrast(target, True).tolist()
            )

    @skipIf(torch is None, "needs torch")
    def test_channel_contributions_include_adapter(self):
        x = torch.randn(12, 16)
        w = torch.randn(9, 16)
        a, c = torch.randn(4, 16), torch.randn(9, 4)
        parts = g.contributions(x, ((None, None, w), (a, c)), 4)
        groups = [0, 2, 3]
        ix = [4 * j + k for j in groups for k in range(4)]
        actual = parts[groups].sum(0)
        out = x[:, ix] @ w[:, ix].T + 2 * (x[:, ix] @ a[:, ix].T) @ c.T
        torch.testing.assert_close(actual, out, atol=2e-5, rtol=1e-5)

    @skipIf(torch is None, "needs torch")
    def test_causal_replay_and_independent_forward(self):
        nn = torch.nn

        class Feed(nn.Module):
            def __init__(self):
                super().__init__()
                self.act_fn = torch.nn.functional.silu
                self.gate_proj = nn.Linear(6, 12, bias=False)
                self.up_proj = nn.Linear(6, 12, bias=False)
                self.down_proj = nn.Linear(12, 6, bias=False)

            def forward(self, x):
                return self.down_proj(
                    self.act_fn(self.gate_proj(x)) * self.up_proj(x)
                )

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = Feed()

            def forward(self, x, *, scale):
                x = x + scale * x.cumsum(1)
                return x + self.mlp(x)

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([Layer(), Layer(), Layer()])
                self.norm = nn.LayerNorm(6)
                self.embed = nn.Embedding(16, 6)

            def forward(self, input_ids, use_cache):
                x = self.embed(input_ids)
                for i, layer in enumerate(self.layers):
                    x = layer(x, scale=(i + 1) * 0.01)
                return SimpleNamespace(last_hidden_state=self.norm(x))

        def pack(engine, items):
            return g.q.m.nt.transfer.batch(items, 0, "cpu")

        with (
            torch.no_grad(),
            torch.random.fork_rng(devices=[]),
            patch.object(g, "TASKS", {"small": 3}),
            patch.object(g.h, "DEPTH", 3),
            patch.object(g.b.cut, "BLOCK", 2),
            patch.object(g.b.cut, "COUNT", 6),
            patch.object(g.b.anchor, "SITES", [0, 2]),
            patch.object(g.q, "pack", pack),
        ):
            torch.manual_seed(11)
            engine = SimpleNamespace(model=SimpleNamespace(model=Network()))
            split = {
                "small": [([1, i, 3] + [1] * (i % 2), [i, 2]) for i in range(1, 7)]
            }
            full = [
                {
                    0: (
                        w,
                        (torch.randn(4, 12) * 0.1, torch.randn(6, 4) * 0.1)
                        if i != 1
                        else None,
                    )
                }
                for i, w in enumerate(g.q.core.remember(engine))
            ]
            cuts, orig = [2, 0, 3], [[2, 5], [], [0, 1, 5]]
            book = f.book_for(full, cuts, orig)
            ref = g.reference(engine, split, book)
            g.check_replay(engine, book, ref)
            for mode in g.MODES:
                mask, r = g.run_path(engine, book, ref, cuts, orig, mode=mode)
                f.validate_path(r, cuts)
                f.validate_mask(mask, cuts)
                replay, held = g.run_path(engine, book, ref, cuts, orig, chosen=mask)
                self.assertEqual((replay, held), (mask, r))
                with g.b.change(engine, f.book_for(full, cuts, mask), cuts):
                    final = g.final_states(engine, split)
                self.assertEqual(g.errors(final, ref[2][-1]), held["final"])
                g.check_replay(engine, book, ref)

            import rule_group_gate as gate

            engine.model.lm_head = nn.Linear(6, 16, bias=False)
            other = f.book_for(full, cuts, [[0, 5], [], [2, 3, 5]])
            with (
                patch.object(g.mix, "SIZES", {"small": 6}),
                patch.object(g.mix, "PROBES", ("small",)),
            ):
                cache, base = gate.cache_inputs(engine, split, book, cuts)
                for later in ([], [2]):
                    result = gate.comparison(engine, cache, book, other, cuts, 0, later)
                    chosen = g.mix.flip(book, other, [0, *later])
                    with g.b.change(engine, chosen, cuts):
                        self.assertEqual(g.mix.measure(engine, split), result)
                self.assertRaises(
                    ValueError, gate.comparison, engine, cache, book, other, cuts, 2, [0]
                )
                with g.b.change(engine, book, cuts):
                    self.assertEqual(g.mix.measure(engine, split), base)


class PairedReport(TestCase):
    def test_later_action_excludes_only_its_own_pair(self):
        import rule_group_report as report

        rows = {key: [[1, True] for _ in range(n)] for key, n in f.mix.SIZES.items()}
        complete = report.paired(rows)
        self.assertEqual(len(complete), 56)
        for key, idx in (
            ("product", 5),
            ("measured", 3),
            ("unrelated", 4),
            ("replaced", 4),
            ("ordering", 7),
        ):
            rows[key][idx] = [-1, False]
        self.assertEqual(
            complete - report.paired(rows),
            {("product", 2), ("tools", 3), ("tools", 16), ("ordering", 3)},
        )

    def test_mask_agreement_excludes_padding(self):
        import rule_group_report as report

        end = f.b.cut.COUNT - 1
        data = {
            "original": [[0, 1, end], [], [end]],
            "files": {"new": {"mask": [[0, 2, end], [], [end]]}},
        }
        self.assertEqual(
            list(report.mask_lines(data, SimpleNamespace(PARENT="old"))),
            ["| old | new | 1 | 1 | 1 | 0.12 |"],
        )
        data["files"]["new"]["mask"][2] = []
        self.assertRaises(
            ValueError, list, report.mask_lines(data, SimpleNamespace(PARENT="old"))
        )
