"""Check blocked selection, tool-specific losses and physically matched adapters."""

from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_card_contrast as e
import rule_card_contrast_report as r

try:
    import torch
except ImportError:
    torch = None


def cases(good):
    return [[0, 1, 1] if i in good else [0, -1, 0] for i in range(48)]


class CardContrast(TestCase):
    def test_lost_database_opening_beats_net_score(self):
        before = cases({0, 1, 2, 4})
        safe = cases({0, 2, 4, 5, 6, 7})
        leaky = cases(set(range(1, 48)))
        self.assertGreater(e.score(before, safe), e.score(before, leaky))
        screen = {
            str(i): {"rows": v}
            for i, v in ((1, safe), (3, safe), (8, leaky), (25, cases(range(48))))
        }
        self.assertEqual(e.choose(before, screen, (1, 3, 8, 25)), 1)
        self.assertEqual(r.counts(before, safe)[:7], [4, 1, 0, 2, 2, 1, 1])
        self.assertRaises(ValueError, e.choose, before, screen, (1, 3, 25))

    def test_opening_gain_is_distinct_from_completed_search(self):
        def entries(calls, passed):
            return {
                j: ("web" if j == 4 else "facts", j in calls, j in passed)
                for j in range(5)
            }

        base = entries({0, 1, 4}, {0})
        trial = entries({1, 2, 3}, {1, 2})
        teacher = entries({0, 2, 3}, {2, 3})
        self.assertEqual(
            r.paired(base, trial, teacher, "facts"), [4, 2, 3, 2, 1, 1, 1, 3, 2, 1]
        )
        del teacher[1]
        self.assertRaises(ValueError, r.paired, base, trial, teacher, "facts")

    def test_same_case_requires_every_wording(self):
        samples = {k: cases(set(range(12)) - {i * 4}) for i, k in enumerate(e.PANELS)}
        self.assertEqual(r.retained(samples), [2, 2, 2, 3, 0])
        self.assertRaises(ValueError, e.hits, cases({})[:-1])

    @skipIf(torch is None, "needs torch")
    def test_direction_cap_and_signed_positions(self):
        g = torch.tensor([3.0, 4.0])
        for bound, expected in ((10, 4), (0.4, 0.5)):
            w, s = e.displacement(g, bound)
            self.assertAlmostEqual(s, expected, places=2)
            self.assertAlmostEqual(w.float().norm().item(), expected / 5, places=3)
        self.assertRaises(ValueError, e.displacement, g * 0, 1.0)
        rows = torch.tensor([0, 0, 0, 1, 1])
        for key, sign in zip(e.m.turns.KINDS[:5], e.SIGNS, strict=True):
            need = e.m.c.FACT if sign == 1 else e.m.c.WEB
            labels = torch.tensor([need, 4, 2, need, 2])
            ix, y = e.positions(key, rows, labels)
            self.assertEqual(ix.tolist(), [0, 3, 2, 4])
            self.assertEqual(y, [sign, sign, 0, 0])
            self.assertEqual(e.positions("reading", rows, labels)[1], [0] * 4)
            labels[-1] = 1
            self.assertRaises(ValueError, e.positions, key, rows, labels)

    @skipIf(torch is None, "needs torch")
    def test_nonfinal_export(self):
        params = [(torch.ones(4, i), torch.ones(3, 4)) for i in (6, 7, 6)]
        with patch.object(e.old.r.a, "SITES", [0, 1, 25]):
            new = e.c.extend(params, torch.ones(6), torch.ones(3), site=0)
            self.assertEqual([x.shape[0] for x, _ in new], [5, 4, 4])
            self.assertEqual(e.candidates([0, 1] + [0] * 24), (0, 25))
            self.assertRaises(
                ValueError, e.c.extend, params, torch.ones(6), torch.ones(3), site=4
            )

    @skipIf(torch is None, "needs torch")
    def test_gradient_hooks_and_rollback(self):
        # Two identity layers. The opening projection changes class 0 vs 1.
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [
                    SimpleNamespace(mlp=SimpleNamespace(down_proj=torch.nn.Identity()))
                    for _ in range(2)
                ]

            def forward(self, input_ids, use_cache):
                x = input_ids
                for layer in self.layers:
                    x = layer.mlp.down_proj(x)
                return SimpleNamespace(last_hidden_state=x)

        body = Net()
        head = torch.nn.Linear(2, 2, bias=False)
        head.weight.data.copy_(torch.eye(2))
        engine = SimpleNamespace(model=SimpleNamespace(model=body, lm_head=head))
        tokens = torch.ones(48, 2, 2)
        batch = (
            tokens,
            (
                torch.arange(48),
                torch.ones(48, dtype=torch.long),
                torch.tensor([0, 1] * 24),
            ),
        )
        items = list(range(48))
        with (
            torch.no_grad(),
            patch.object(e.m.c, "FACT", 0),
            patch.object(e.m.c, "WEB", 1),
            patch.object(e.c, "opening_batches", return_value=[batch]),
        ):
            first = e.q.forward(engine, batch)
            dirs = e.directions(engine, items, (0, 1))
            for i, (v, _) in dirs.items():
                self.assertGreater(v[0], 0)
                self.assertAlmostEqual(float(v[0] + v[1]), 0)
                result = e.intervention(engine, items, i, torch.ones(2), -v)
                self.assertEqual(e.hits(result), set(range(1, 48, 2)))
            torch.testing.assert_close(first, e.q.forward(engine, batch))
