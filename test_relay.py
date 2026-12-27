"""Independent checks on the relay task, exchange, label integrity and splits."""

import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import relay_edit as edit
from relay_study import DESIGN, check, panel, protocol
from skills_probe import digest


class RelayTests(unittest.TestCase):
    def test_teacher_changes_match_filtered_targets_and_count_all_tokens(self):
        from relay_report import training_changes

        for split in ("fit", "depth_fit"):
            qs = panel(split)
            quick = [
                {"uid": q.uid, "answer": q.gold, "done": True, "tokens": 2} for q in qs
            ]
            slow = [dict(r, tokens=10) for r in quick]
            indices = [
                i for i, q in enumerate(qs) if split == "fit" or q.uid.endswith("-2-0")
            ]
            repair, loss, same, other, cut, invalid = indices[:6]
            for i in (repair, loss, same, other):
                wrong = sorted(set(qs[i].options) - {qs[i].gold})
                if i != loss:
                    quick[i]["answer"] = wrong[0]
                if i != repair:
                    slow[i]["answer"] = wrong[int(i == other)]
            quick[cut].update(done=False, answer="")
            slow[invalid].update(answer="AA")
            data = training_changes(split, quick, slow)
            n = 384 if split == "fit" else 96
            self.assertEqual(
                next(iter(data.values())), [n - 6, 1, 1, 1, 1, 2, n * 2, n * 10]
            )
            self.assertEqual(sum(r[0] for r in data.values()), len(qs) - 6)
            with self.assertRaises(ValueError):
                training_changes(split, quick[::-1], slow)
        with self.assertRaises(ValueError):
            training_changes("test", quick, slow)

    def test_output_failures_cost_whole_pairs(self):
        from relay_report import comparison, scores

        qs = panel("test")
        rows = [{"uid": q.uid, "answer": q.gold, "done": True} for q in qs]
        original = scores(rows, "test")
        self.assertEqual([len(v) for v in original[:3]], [192, 96, 24])
        rows[0].update(answer="", done=False)
        rows[2]["answer"] = "invalid"
        rows[8]["answer"] = qs[10].gold
        a, b, c, bad, cut = scores(rows, "test")
        self.assertEqual((len(a), len(b), len(c), bad, cut), (189, 94, 22, 1, 1))
        self.assertEqual(comparison(b, original[1], "test")[:3], (0, 2, "-2.08"))

    def test_queue_and_independent_guards(self):
        from campaign import plan
        from relay_study import ARMS, ROOT, edited, source
        from width_study import SEEDS

        runs = list(plan())
        jobs = {j.key: j for j in runs}
        self.assertEqual(len(jobs), len(runs))
        for seed in SEEDS:
            for arm in ARMS:
                name = edited(seed, arm)
                train = jobs["train-" + name]
                reload = jobs["reload-" + name]
                self.assertIn(ROOT / source(seed) / "complete.json", train.requires)
                self.assertEqual(
                    jobs["relay-teacher"].marker in train.requires,
                    not arm.startswith("key"),
                )
                self.assertIn(train.marker, reload.requires)
                for kind in ("reasoning-guard-", "mcp-"):
                    self.assertIn(reload.marker, jobs[kind + name].requires)

    def test_solve_all_tasks_independently(self):
        seen = set()
        for split, (_, n) in DESIGN.items():
            qs = panel(split)
            self.assertEqual(len(qs), 8 * n)
            for i, q in enumerate(qs):
                self.assertNotIn(q.prompt, seen)
                seen.add(q.prompt)
                edges = re.findall(r"([A-Z]) (?:->|to) ([A-Z])", q.prompt)
                links = dict(edges)
                self.assertEqual(len(links), 12 if split == "longer" else 8)
                self.assertEqual(len(set(links.values())), len(links))
                start = re.search(r"(?:station|enters at) ([A-Z])\.", q.prompt)[1]
                self.assertEqual(links[start], q.box)
                for _ in range(len(links) // 4):
                    start = links[start]
                self.assertEqual(start, q.gold)
                self.assertIn(start, q.options)
                self.assertNotEqual(q.gold, qs[i ^ 2].gold)
                self.assertEqual(q.gold, qs[i ^ 4].gold)
                self.assertNotEqual(q.prefix, qs[i ^ 4].prefix)
                self.assertEqual(q.prefix, qs[i ^ 1].prefix)
                self.assertFalse(set(q.options) & set(qs[i ^ 1].options))

    def test_balanced_labels_survive_interchange(self):
        qs = panel("fit")
        for arm in edit.ARMS:
            for bit in range(2):
                donors, targets = edit.permutation(arm, bit)
                self.assertEqual(sorted(donors), list(range(16)))
                self.assertEqual(sorted(targets), list(range(16)))
                for i, (d, t) in enumerate(zip(donors, targets, strict=True)):
                    self.assertEqual(qs[t].box, qs[d].box)
                    self.assertEqual(qs[t].prefix, qs[d].prefix)
                    self.assertEqual(qs[t].options, qs[i].options)
                    if i != d:
                        self.assertNotIn(qs[d].gold, qs[t].options)
                changed = sum(qs[i].gold != qs[t].gold for i, t in enumerate(targets))
                self.assertEqual(
                    changed, 0 if arm in ("sham", "plain", "keyplain") else 4
                )

    def test_activation_scope_gradient_and_cleanup(self):
        layer = torch.nn.Identity()
        h = torch.randn(16, 10, 3, requires_grad=True)
        donors, _ = edit.permutation("cross", 1)
        with (
            self.assertRaisesRegex(RuntimeError, "injected"),
            edit.exchange(layer, 3, donors),
        ):
            out = layer(h)
            self.assertTrue(out[:, 3:7].equal(h[donors, 3:7]))
            self.assertTrue(out[:, :3].equal(h[:, :3]))
            self.assertTrue(out[:, 7:].equal(h[:, 7:]))
            out[8].sum().backward()
            self.assertEqual(h.grad[donors[8]].sum(), 12)
            self.assertEqual(h.grad[8].sum(), 18)
            raise RuntimeError("injected")
        self.assertIs(layer(h), h)

    def test_matched_answers_preserve_mistakes(self):
        direct = [
            {"uid": q.uid, "answer": "X", "done": True, "tokens": 2}
            for q in panel("fit")
        ]
        long = [dict(r, answer="A") for r in direct]
        long[0]["answer"] = "BAD"
        direct[1].update(done=False, answer="")
        labels = edit.matched(direct, long)
        self.assertEqual(labels["deliberating"][:3], [None, None, "A"])
        self.assertEqual(labels["direct"][:3], [None, None, "X"])
        data = {
            "model": "t",
            "mode": "direct",
            "protocol": protocol("fit"),
            "rows": direct,
        }
        check(data, "t", "fit", "direct")
        for bad in (direct[::-1], direct[:-1], direct + [direct[0]]):
            with self.assertRaises(ValueError):
                check(dict(data, rows=bad), "t", "fit", "direct")
        with self.assertRaises(ValueError):
            edit.matched(long, direct[::-1])

    def test_tiny_merged_update(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(8, 8)

            def forward(self, h):
                return self.proj(h).cumsum(dim=1)

        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Block(), Block()])
                self.embed = torch.nn.Embedding(32, 8)

            def forward(self, input_ids, use_cache):
                h = self.embed(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return SimpleNamespace(last_hidden_state=h)

        net = Network().requires_grad_(False)
        engine = SimpleNamespace(
            model=SimpleNamespace(
                model=net, lm_head=torch.nn.Linear(8, 32).requires_grad_(False)
            ),
            tok=SimpleNamespace(eos_token_id=30, encode=lambda x, **kw: [int(x)]),
        )
        targets = [str(j) for j in range(16)]
        x = torch.arange(16 * 10).reshape(16, 10) % 30
        mods = [layer.proj for layer in net.layers]
        before = mods[0].weight.detach().clone()
        info = {"seed": 317, "labels": digest(targets), "arm": "cross", "site": 1}
        with (
            patch.object(edit, "tensors", return_value=(x, torch.arange(16), 3)),
            patch.object(edit, "labels", return_value=targets),
        ):
            count = edit.fit(engine, info, mods, [])
        self.assertEqual(count, 256)
        self.assertFalse(mods[0].weight.equal(before))
        self.assertTrue(all(not m._forward_hooks for m in mods))
