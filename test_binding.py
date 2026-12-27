"""Check matching, gradients, and the physical grouped-query layout on CPU."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from binding import CELLS, COUNTS, SPLITS, groups, questions, summarize
from binding_edit import edited, indices, validate_shape
from binding_probe import (
    DEPTH,
    FAN,
    HEADS,
    KV,
    SELECT,
    SPAN,
    coefficients,
    gated,
    rank,
    reduce_cells,
)
from binding_protect import protect
from core_fit import layers_of, ntext
from host_snapshot import fingerprint
from skills_probe import digest


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            num_attention_heads=HEADS,
            num_key_value_heads=KV,
            head_dim=SPAN,
            hidden_size=8,
        )
        self.model = nn.Module()
        self.model.config = self.config
        self.model.layers = nn.ModuleList()
        for _ in range(DEPTH):
            layer = nn.Module()
            attn = nn.Module()
            attn.num_key_value_groups = FAN
            attn.q_proj = nn.Linear(8, HEADS * SPAN, bias=False)
            attn.k_proj = nn.Linear(8, KV * SPAN, bias=False)
            attn.v_proj = nn.Linear(8, KV * SPAN, bias=False)
            attn.o_proj = nn.Linear(HEADS * SPAN, 8, bias=False)
            layer.self_attn = attn
            self.model.layers.append(layer)

    def num_parameters(self):
        return sum(w.numel() for w in self.parameters())

    def forward(self, x):
        attn = self.model.layers[0].self_attn
        q, k, v = [
            m(x).unflatten(-1, (-1, SPAN)).transpose(1, 2)
            for m in (attn.q_proj, attn.k_proj, attn.v_proj)
        ]
        out = nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(FAN, 1), v.repeat_interleave(FAN, 1), is_causal=True
        )
        return attn.o_proj(out.transpose(1, 2).flatten(-2))


class BindingTests(unittest.TestCase):
    def test_cases_select_by_name(self):
        seen = set()
        for tag in SPLITS:
            qs = questions(tag)
            self.assertEqual(len(qs), COUNTS[tag] * 16)
            self.assertEqual(len({q.prompt for q in qs}), len(qs))
            rows = []
            for i, (names, total, values) in enumerate(groups()[tag]):
                signature = (total, *sorted(values))
                self.assertNotIn(signature, seen)
                seen.add(signature)
                for j, (order, target, other, op) in enumerate(CELLS):
                    q = qs[16 * i + j]
                    self.assertIn(names[target], q.prompt)
                    self.assertEqual(
                        q.answer, str(total - values[target] if op else values[target])
                    )
                    self.assertEqual(q.answer, qs[16 * i + (j ^ 2)].answer)
                    self.assertNotEqual(q.answer, qs[16 * i + (j ^ 4)].answer)
                    pred = str(total - values[order] if op else values[order])
                    rows.append(
                        {
                            "uid": q.uid,
                            "domain": q.domain,
                            "pred": pred,
                            "correct": pred == q.answer,
                            "done": True,
                        }
                    )
            results, flips = summarize(tag, {"rows": rows[::-1], "digest": digest(qs)})
            self.assertEqual(flips, [0, 0])
            self.assertTrue(all(results["subtract0"].values()))
            self.assertFalse(any(results["read1"].values()))
            self.assertFalse(any(results["all"].values()))

    def test_position_pooling_and_group_scores(self):
        x = torch.tensor(
            [[2 * op + (order ^ target) for order, target, _, op in CELLS]],
            dtype=torch.float32,
        )
        self.assertEqual(reduce_cells(x).tolist(), [[0, 1, 2, 3]])
        g = torch.zeros(2, 16, DEPTH, HEADS)
        g[:, :, :, ::FAN] = torch.arange(KV).float()
        g[:, x[0] == 3, :, 3] = 10
        g[:, x[0] == 0, :, 3] = -20
        result = rank(g)
        self.assertEqual(len(result["focus"]), SELECT)
        self.assertFalse(any(site[1] == 3 for site in result["focus"]))
        self.assertTrue(all(0 not in pair for pair in result["trim"]))
        for arm in result:
            coefficients(result, arm, "cpu")
        with self.assertRaises(ValueError):
            indices([2, 2], "cpu")

    def test_bookings(self):
        from binding_joint import COUNT, GRID, design, metrics
        from binding_joint import questions as fresh

        cases = fresh()
        self.assertEqual(len({q.prompt for q in cases}), COUNT * len(GRID))
        num = set()
        for i, (total, teams, base, alt) in enumerate(design()):
            self.assertEqual(sum(a != b for a, b in zip(base, alt, strict=True)), 1)
            for pair in (base, alt):
                item = (total, *sorted(pair))
                self.assertNotIn(item, num)
                num.add(item)
            for j, (order, v, r) in enumerate(GRID):
                q = cases[i * len(GRID) + j]
                a, b = (base, alt)[v]
                self.assertEqual(q.answer, str(total - (a, b, a + b)[r]))
                self.assertEqual(q.answer, cases[i * len(GRID) + (j + 6) % 12].answer)
                self.assertLess(
                    q.prompt.index(teams[order]), q.prompt.index(teams[1 - order])
                )
                self.assertEqual(
                    q.domain,
                    "both" if r == 2 else ("first" if r == order else "second"),
                )
        rows = [
            {
                "uid": q.uid,
                "domain": q.domain,
                "correct": True,
                "pred": q.answer,
                "done": True,
            }
            for q in cases
        ]
        rows[0].update(correct=False, pred="", done=False)
        rows[-1].update(correct=False, pred="0")
        summary = metrics({"digest": digest(cases), "rows": rows[::-1]})
        self.assertEqual(
            {k: sum(v.values()) for k, v in summary.items()},
            {"first": 47, "second": 48, "single": 47, "both": 47, "all": 46},
        )

    def test_arithmetic_projection(self):
        d = torch.ones(3)
        rows = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        adjusted = protect(d, rows)
        torch.testing.assert_close(d.norm(), adjusted.norm())
        self.assertLess((rows @ adjusted).norm(), (rows @ d).norm() / 100)
        torch.testing.assert_close(protect(d, torch.zeros_like(rows)), d)
        with self.assertRaises(ValueError):
            protect(torch.zeros_like(d), rows)
        with self.assertRaises(ValueError):
            protect(d, rows, 0.0)

    def test_actual_projection_changes_match_intervention(self):
        torch.manual_seed(244)
        net = Tiny().eval()
        engine = SimpleNamespace(model=net)
        x = torch.randn(3, 5, 8)
        initial = fingerprint(net)
        before = ntext(engine)
        for arm, sites in (
            ("focus", [[0, i, (-1) ** i] for i in range(SELECT)]),
            ("trim", [[1, 6]] * DEPTH),
            ("guard", (torch.rand(DEPTH, HEADS) + 0.5).tolist()),
        ):
            gates = (
                torch.tensor(sites)[:, None, :]
                if arm == "guard"
                else coefficients({arm: sites}, arm, "cpu")
            )
            with gated(layers_of(engine), gates):
                expected = net(x)
            with (
                self.assertRaises(RuntimeError),
                edited(engine, {"arm": arm, "sites": sites}),
            ):
                validate_shape(engine, arm, before)
                torch.testing.assert_close(net(x), expected, atol=2e-6, rtol=1e-5)
                self.assertNotEqual(fingerprint(net), initial)
                raise RuntimeError("Simulated interruption")
            validate_shape(engine, "source", before)
            self.assertEqual(fingerprint(net), initial)
            self.assertTrue(
                all(
                    not layer.self_attn.o_proj._forward_pre_hooks
                    for layer in layers_of(engine)
                )
            )

    def test_gradient_describes_each_example(self):
        torch.manual_seed(702)
        net = Tiny().eval().requires_grad_(False)
        x = torch.randn(3, 6, 8)
        gates = torch.ones(DEPTH, 3, HEADS, requires_grad=True)
        with gated(net.model.layers, gates):
            target = net(x)[:, 3, 2]
            (grad,) = torch.autograd.grad(target.sum(), gates)
        self.assertGreater(grad[0, 1].abs().sum().item(), 0)
        perturbed = gates.detach().clone()
        perturbed[0, 1, 2] += 0.25
        with gated(net.model.layers, perturbed):
            actual = net(x)[:, 3, 2]
        self.assertAlmostEqual(
            float(actual[1] - target.detach()[1]), float(0.25 * grad[0, 1, 2]), places=5
        )
        torch.testing.assert_close(actual[[0, 2]], target[[0, 2]])
