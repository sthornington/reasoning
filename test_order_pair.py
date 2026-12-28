"""Numerical and lineage checks for fixed-budget joint site selection."""

import tempfile
import unittest
from pathlib import Path

import torch

import layer_reserve
import order_pair as p
import state_tools


class Allocation(unittest.TestCase):
    def test_balanced_actions(self):
        x, y = p.examples()
        self.assertEqual(len(x), 48)
        for i in range(0, 48, 4):
            self.assertEqual(y[i : i + 2], y[i + 2 : i + 4])
            for j in [i, i + 1]:
                self.assertEqual(x[j][0], x[j + 2][0])
                self.assertCountEqual(x[j][1].splitlines(), x[j + 2][1].splitlines())
            self.assertEqual(y[i + 1], "WEB")
            self.assertNotEqual(y[i], "WEB")
        self.assertFalse(set(x) & set(p.f.panel("training")))

    def test_score_requires_both_states_and_both_orders(self):
        keys = ["yes", "web"] * 24
        tokens = {"yes": {1, 2}, "web": {3}}
        logits = torch.zeros(48, 6)
        logits[::2, 2] = 4
        logits[1::2, 3] = 3
        logits[0, 1] = 5
        logits[9, 5] = 7
        result = p.score(logits, keys, tokens)
        self.assertEqual(result["hits"], 11)
        vals = [3.0] * 12
        vals[2] = -4.0
        self.assertEqual(result["margin"], vals)
        self.assertRaises(ValueError, p.score, logits[:24], keys, tokens)

    def test_joint_selection(self):
        sites = [1, 2, 3, 4]
        single = [0, 4, 3, 2, 1]
        rows = {}
        for combo in p.contrasts(sites):
            value = sum(single[i] for i in combo)
            if combo == (1, 2):
                value = 0
            if combo == (2, 4):
                value = 8
            rows[p.label(combo)] = {"margin": [value] * 12, "hits": 5}
        result = p.select(sites, rows)
        self.assertEqual(
            result,
            {
                "chosen": [2, 4],
                "other": [1, 3],
                "additive": [1, 2],
                "wanted": 4,
                "actual": 8,
                "single_pair": 0,
            },
        )
        rows.pop("1,3")
        self.assertRaises(ValueError, p.select, sites, rows)

    def test_rank_spending_and_genuine_mixed_export(self):
        g = p.d.base.tensors.library()
        rng = torch.Generator().manual_seed(471)
        parent = [
            (
                torch.randn(8, 64, generator=rng).half(),
                torch.randn(48, 8, generator=rng).half(),
            )
            for _ in range(12)
        ]
        sites = [0, 4, 7, 8]
        reduced, costs, ids = p.donors(parent, sites)
        self.assertFalse(set(sites) & set(ids))
        self.assertEqual(len(ids), 6)
        self.assertEqual(
            ids, sorted(sorted(set(range(12)) - set(sites), key=costs.__getitem__)[:6])
        )
        full = p.o.expand(
            parent,
            {i: (torch.rand(12, 64).half(), torch.rand(48, 12).half()) for i in sites},
            1.0,
        )
        mixed = p.mix(reduced, full, sites[:2])
        self.assertRaises(ValueError, p.mix, reduced, full, [4, 4])
        self.assertEqual(sum(len(a) for a, b in mixed), len(parent) * 8)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "mixed.gguf"
            restored = p.save(g, file, mixed)
            original = Path(tmp) / "normal.gguf"
            p.d.export(g, original, parent)
            self.assertEqual(file.stat().st_size, original.stat().st_size)
            book = g.GGUFReader(str(file))
            self.assertEqual(book.fields[g.Keys.Adapter.LORA_ALPHA].contents(), 0)
            for i, ((a, b), (x, y)) in enumerate(zip(mixed, restored, strict=True)):
                self.assertTrue(a.equal(x) and b.equal(y))
                u, v = [
                    torch.from_numpy(t.data.copy())
                    for t in book.tensors[2 * i : 2 * i + 2]
                ]
                torch.testing.assert_close(
                    v.float() @ u.float(), 2 * (b.float() @ a.float())
                )

    def test_phase_inputs(self):
        for kind in p.f.MODELS:
            self.assertEqual(len(p.arms(kind)), 4)
            self.assertEqual(p.job(kind).requires, (p.o.marker(kind),))
            for k in p.arms(kind):
                self.assertEqual(p.f.receipt(k), p.marker(kind))
                self.assertEqual(
                    state_tools.adapter_files(k), (p.f.model(k), p.f.path(k))
                )
                self.assertEqual(layer_reserve.adapter_base(k), p.f.model(k))
