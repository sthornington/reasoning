import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import logic_fit as f
import logic_patch as lp
from host_snapshot import fingerprint
from inquiry import write


class TinyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        self.embed = torch.nn.Embedding(32, 40)
        for _ in range(4):
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.self_attn.o_proj = torch.nn.Linear(40, 40, bias=False)
            self.layers.append(layer)

    def forward(self, input_ids, use_cache=False):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = h + layer.self_attn.o_proj(h)
        return SimpleNamespace(last_hidden_state=h)


class EditTests(unittest.TestCase):
    def test_difference_targets(self):
        options = torch.tensor([[0, 1, 2, 3]] * 4)
        labels = torch.tensor([0, 5, 1, 5, 2, 5, 2, 5])
        scores = torch.zeros((8, 6), requires_grad=True)
        delta = f.objective(scores, labels, options, True) - f.objective(
            scores, labels, options, False
        )
        self.assertAlmostEqual(float(delta.detach()), 1.0, places=5)
        grad = torch.autograd.grad(delta, scores)[0]
        self.assertLess(grad[0, 0], 0)
        self.assertGreater(grad[0, 1], 0)
        self.assertTrue(torch.equal(grad[0], -grad[2]))
        self.assertEqual(grad[4:].count_nonzero(), 0)
        self.assertEqual(grad[1::2].count_nonzero(), 0)

    def test_projection_not_just_shrinkage(self):
        torch.manual_seed(2001)
        a, b, x = torch.randn(4, 13), torch.randn(6, 4), torch.randn(5, 13)
        x = torch.cat((x, x))
        p, n = lp.choose_delta(a, b, x, "project")
        c, _ = lp.choose_delta(a, b, x, "shrink")
        self.assertLess(n, 1.0)
        torch.testing.assert_close(c.norm(), p.norm())
        self.assertLess((x @ p.T).norm(), 1.0e-5 * (x @ c.T).norm())

    def test_region_assignment_and_interaction(self):
        ids = torch.tensor([[4, 7, 2, 3], [4, 6, 2, 3], [4, 7, 1, 3], [4, 6, 1, 3]])
        ends = torch.tensor([3, 3, 3, 3])
        self.assertEqual(lp.locality.regions(ids, ends).tolist(), [[8, 1, 2, 4]] * 4)
        ids[0, 2] = 6
        self.assertRaises(ValueError, lp.locality.regions, ids, ends)
        # A shared 6-unit interaction divides equally between the two participants.
        scores = [10 + (i & 1) + 6 * ((i & 5) == 5) for i in range(16)]
        self.assertEqual(lp.locality.attribute(scores), [4, 0, 3, 0])
        self.assertRaises(ValueError, lp.locality.attribute, scores[:-1])

    def test_merge_rollback_and_independent_replay(self):
        torch.manual_seed(1801)
        model = torch.nn.Module()
        model.model = TinyBackbone()
        model.lm_head = torch.nn.Linear(40, 32, bias=False)
        model = model.to(torch.bfloat16).eval()
        engine = SimpleNamespace(model=model, tok=None)
        fp = fingerprint(model)
        before = copy.deepcopy(model.state_dict())
        saved = {}

        def snapshot(student, tmp):
            saved["weights"] = copy.deepcopy(student.model.state_dict())
            write(
                tmp / "export.json",
                {
                    "digest": fingerprint(student.model),
                    "parameters": sum(x.numel() for x in student.model.parameters()),
                    "bytes": 123,
                },
            )

        def source(key):
            if key == "original":
                return engine, fp
            loaded = copy.deepcopy(engine)
            loaded.model.load_state_dict(saved["weights"])
            return loaded, fingerprint(loaded.model)

        def inputs(tok, i, device):
            return torch.tensor([[1, 2, 3, 4 + i], [4, 3, 2, 1 + i]]), torch.tensor(
                [3, 3]
            )

        def quartets(engine):
            tokens = torch.tensor(
                [[3, 2, 9, 8], [3, 1, 9, 8], [3, 2, 7, 8], [3, 1, 7, 8]]
            ).repeat(18, 1)
            ends = torch.full((72,), 3)
            choices = torch.tensor([[1, 2], [2, 1]]).repeat(36, 1)
            labels = torch.tensor([1, 2, 3, 3]).repeat(18)
            yield tokens, ends, choices, labels, lp.locality.regions(tokens, ends)

        factors = {
            f"{i}.{k}": torch.randn(*shape) * 0.1
            for i in range(4)
            for k, shape in [("A", (8, 40)), ("B", (40, 8))]
        }
        meta = {"spec": {"indices": [3, 0, 1, 2], "source": fp}, "mode": "project"}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(lp, "LAB", Path(folder)),
            patch.dict(lp.m.MODELS, {"parent": "original"}),
            patch.object(lp, "load_checked", side_effect=source),
            patch.object(lp, "store", side_effect=snapshot),
            patch.object(lp, "inputs", side_effect=inputs),
            patch.object(lp.locality, "batches", side_effect=quartets),
            patch.object(lp, "configuration", return_value=meta),
            patch("safetensors.torch.load_file", return_value=factors),
        ):
            write(
                lp.LAB / "original/export.json",
                {
                    "digest": fp,
                    "parameters": sum(x.numel() for x in model.parameters()),
                    "bytes": 123,
                },
            )
            lp.patch("parent", "protected")
            self.assertEqual(fingerprint(model), fp)
            self.assertEqual(
                {
                    k
                    for k, v in saved["weights"].items()
                    if not torch.equal(v, before[k])
                },
                {f"model.layers.{i}.self_attn.o_proj.weight" for i in range(4)},
            )
            lp.verify("parent", "protected")
            self.assertTrue(lp.marker("parent", "protected").is_file())
            saved["weights"]["lm_head.weight"].zero_()
            with self.assertRaises(ValueError):
                lp.verify("parent", "protected")
