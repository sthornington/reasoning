import unittest

from operands import COUNTS, ROLES, TESTS, key, metrics, panels, questions
from skills_probe import digest
from subtraction import inputs


class OperandTests(unittest.TestCase):
    def test_distinct_matched_numbers(self):
        seen = set()
        for examples in inputs().values():
            for t, a, b, d in examples:
                seen.update((key(t, a, b), key(t, a, b + d)))
        for tag, n in COUNTS.items():
            qs = questions(tag)
            self.assertEqual(len(qs), n * 6)
            self.assertEqual(len({q.uid for q in qs}), n * 6)
            for i, (base, other) in enumerate(panels()[tag]):
                for triple in (base, other):
                    k = key(*triple)
                    self.assertNotIn(k, seen)
                    seen.add(k)
                for j, role in enumerate(ROLES):
                    p, q = qs[i * 6 + j * 2 : i * 6 + j * 2 + 2]
                    self.assertEqual(p.domain, role)
                    self.assertEqual(
                        sum(x != y for x, y in zip(p.prompt, q.prompt, strict=True)), 1
                    )
                    self.assertEqual(len(p.answer), 2)
                    self.assertEqual(
                        int(p.answer) - int(q.answer),
                        (1, 10)[i // 2 % 2] if j in (2, i % 2) else 0,
                    )

    def test_one_step_shortcut_never_passes(self):
        for tag in TESTS:
            qs = questions(tag)
            rows = []
            for i, q in enumerate(qs):
                t, a, _b = panels()[tag][i // 6][i % 2]
                value = str(t - a) if q.domain == "both" else q.answer
                rows.append(
                    {
                        "uid": q.uid,
                        "domain": q.domain,
                        "pred": value,
                        "correct": q.answer == value,
                        "done": True,
                    }
                )
            data = {"digest": digest(qs), "rows": rows[::-1]}
            result, shortcuts = metrics(tag, data)
            self.assertEqual(shortcuts, 2 * COUNTS[tag])
            self.assertEqual(sum(result["one"].values()), COUNTS[tag])
            self.assertFalse(any(result["all"].values()))
            self.assertFalse(any(result["both"].values()))
            data["rows"].pop()
            with self.assertRaises(ValueError):
                metrics(tag, data)

    def test_worst_two_digit_likelihood(self):
        import torch

        from operand_probe import aggregate, choose

        # Two matched families with opposite assignments of the changed operand.
        logps = -torch.arange(24, dtype=torch.float32)
        self.assertEqual(
            aggregate(logps).tolist(), [[-21, -3, -11, -19], [-45, -35, -27, -43]]
        )
        with self.assertRaises(ValueError):
            aggregate(logps[:-1])
        with self.assertRaises(ValueError):
            aggregate(logps * float("nan"))
        sites = choose(list(range(26)))
        self.assertEqual(sites["soft"], [25, 24, 23, 22, 21, 20])
        self.assertEqual(set(sites["weak"]), set(range(6)))

    def test_preserve_digit_distributions_under_shuffle(self):
        import torch

        from operand_fit import loss_function, targets

        examples = questions("fit")
        dataset = {
            "rows": [
                {
                    "uid": q.uid,
                    "scores": [
                        [-(i % 40 + 1) * j / 50 for j in range(10)],
                        [-(i + 1) * j / 100 for j in range(10)],
                    ],
                }
                for i, q in enumerate(examples)
            ]
        }
        y, actual = targets(examples, dataset, "soft", "cpu")
        ys, shuffled = targets(examples, dataset, "shuffle", "cpu")
        self.assertTrue(torch.equal(ys, y))
        self.assertFalse(torch.equal(actual, shuffled))
        for p in range(2):
            for i in range(10):
                use = y[:, p] == i
                torch.testing.assert_close(
                    actual[use, p].sort(0).values, shuffled[use, p].sort(0).values
                )
        _, keys = targets(examples, dataset, "keys", "cpu")
        self.assertTrue(torch.equal(keys.argmax(-1), y))
        ids = list(range(5, 15))
        indices = [18, 1, 100]
        logits = torch.randn(12, 18, requires_grad=True)
        gold = torch.zeros(3, 4, dtype=torch.long)
        gold[:, 1:3] = y[indices] + 5
        loss = loss_function(ids, y, actual)
        cost = loss(indices, logits, gold.flatten())
        cost.backward()
        self.assertGreater(float(cost.detach()), 0)
        self.assertEqual(logits.grad[::4].abs().sum().item(), 0)
        self.assertEqual(logits.grad[3::4].abs().sum().item(), 0)
        self.assertGreater(logits.grad[2::4].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            loss(indices, logits, gold.flatten().roll(1))

    def test_merged_feed_forward_edit_matches_adapter_and_rolls_back(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import torch
        from torch import nn

        import transfer
        from host_snapshot import fingerprint
        from operand_fit import loss_function

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(18, 12)
                blocks = []
                for _ in range(3):
                    layer = nn.Module()
                    layer.mlp = nn.Module()
                    layer.mlp.down_proj = nn.Linear(12, 12, bias=False)
                    blocks.append(layer)
                self.layers = nn.ModuleList(blocks)

            def forward(self, input_ids, use_cache=False):
                hidden = self.embed(input_ids)
                for layer in self.layers:
                    hidden = hidden + layer.mlp.down_proj(hidden)
                return SimpleNamespace(last_hidden_state=hidden)

        torch.manual_seed(3121)
        net = nn.Module()
        net.model = Tiny()
        net.lm_head = nn.Linear(12, 18, bias=False)
        net.requires_grad_(False)
        engine = SimpleNamespace(model=net, tok=SimpleNamespace(pad_token_id=0))
        original = fingerprint(net)
        layers = [net.model.layers[0], net.model.layers[2]]
        saved = [layer.mlp.down_proj.weight for layer in layers]
        args = SimpleNamespace(seed=89, rank=3, batch=2, lr=0.002)
        labels = torch.tensor([[i, i + 1] for i in range(6)])
        extra = loss_function(
            list(range(5, 15)), labels, torch.nn.functional.one_hot(labels, 10).float()
        )
        rows = [([2, i + 4], [1, i + 5, i + 6, 3]) for i in range(6)]
        batch = transfer.batch
        with (
            patch.object(
                transfer, "batch", lambda pairs, pad, device: batch(pairs, pad, "cpu")
            ),
            patch.object(transfer, "encode", lambda tok, q: q),
        ):
            merges = transfer.fit(
                engine,
                rows,
                args,
                adapter_layers=layers,
                down_only=True,
                token_loss=extra,
            )
        self.assertEqual(fingerprint(net), original)
        tokens = batch(rows, 0, "cpu")[0]
        with torch.no_grad():
            reference = net.model(tokens).last_hidden_state
            for merge in merges:
                merge()
            self.assertNotEqual(fingerprint(net), original)
            self.assertEqual(len(merges), 2)
            torch.testing.assert_close(net.model(tokens).last_hidden_state, reference)
            for layer, w in zip(layers, saved, strict=True):
                layer.mlp.down_proj.weight = w
            self.assertEqual(fingerprint(net), original)
