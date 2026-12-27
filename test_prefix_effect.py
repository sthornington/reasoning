import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import prefix_effect as p
from host_snapshot import fingerprint


class Block(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate_proj = torch.nn.Linear(6, width, bias=False)
        self.up_proj = torch.nn.Linear(6, width, bias=False)
        self.down_proj = torch.nn.Linear(width, 6, bias=False)
        self.intermediate_size = width

    def forward(self, x):
        return self.down_proj(self.gate_proj(x).tanh() * self.up_proj(x))


class Stack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        self.emb = torch.nn.Embedding(40, 6)
        for _ in range(3):
            layer = torch.nn.Module()
            layer.mlp = Block(7)
            self.layers.append(layer)

    def forward(self, input_ids, use_cache):
        x = self.emb(input_ids)
        for l in self.layers:
            x = x + l.mlp(x.cumsum(dim=1) / 6.0)
        return SimpleNamespace(last_hidden_state=x)


def tiny():
    model = torch.nn.Module()
    model.model = Stack()
    model.lm_head = torch.nn.Linear(6, 40, bias=False)
    parent = SimpleNamespace(model=model)
    small = copy.deepcopy(parent)
    for layer in small.model.model.layers:
        layer.mlp = Block(4)
    return small, parent


class Prefix(unittest.TestCase):
    def test_pairs(self):
        qs = [[6, 34], [3, 4, 34]]
        ps = [[3, 4, 8, 9, 6], []]
        batches = list(p.crossed(qs, ps))
        self.assertEqual([v for v, _ in batches], [qs[0] + ps[0], qs[1] + ps[0], *qs])
        self.assertEqual(batches[1][1][:4], [2, 6, 7, 7])
        self.assertEqual(batches[-1][1][:3], [2, 2, 2])
        self.assertRaises(ValueError, list, p.crossed(qs, [[35], []]))
        cases = [q for split in p.SPLITS for q in p.questions(split)]
        self.assertEqual(len(cases), len({q.prompt for q in cases}))

    def test_same_bias_cancels(self):
        targets = (
            torch.tensor([0.8, 0.2, 0.3, 0.7]).view(1, 1, 2, 1, 2).expand(1, 2, 2, 3, 2)
        )
        biased = targets + torch.tensor([0.1, -0.1])
        mask = p.focus(targets, torch.tensor([[1, 2, 2]] * 4))
        self.assertEqual(mask[0].sum().item(), 4)
        row = p.scores(biased, targets, mask)[0]
        self.assertAlmostEqual(row[0], 0, 6)
        self.assertAlmostEqual(row[2], 0.1, 6)
        self.assertAlmostEqual(row[3], 0.5, 6)
        self.assertAlmostEqual(p.scores(targets.flip(2), targets, mask)[0][0], 0.5, 6)

    def test_restore_and_rollback(self):
        small, parent = tiny()
        fp = fingerprint(small.model)
        ids = p.encode([[3, 34], [6, 3, 34]], [[4] * 22, [3] * 9], 0, "cpu")
        with torch.inference_mode(), patch.object(p, "LAYERS", [0, 1, 2]):
            result = p.measure(
                small, parent, [(ids, [22, 9])], {"selected": [0, 2], "all": [0, 1, 2]}
            )
            self.assertEqual(result["all"][0][:3], [0.0, 0.0, 0.0])
            self.assertGreater(result["small"][0][2], 0)
        self.assertEqual(fp, fingerprint(small.model))

    def test_controls_and_integrity(self):
        data = {}
        lengths = {}
        for k in ("map", "rep"):
            n = len(p.questions(k))
            lengths[k] = [96] * n
            data[k] = {a: [[0.5, 0.4, 0.3, 0.2]] * (n // 2) for a in ("small", *p.SETS)}
        for i in p.LAYERS:
            data["map"][str(i)] = [[i / 40.0, 0.4, 0.3, 0.2]] * 8
        selection = p.select(data["map"])
        self.assertEqual(selection["selected"], list(range(4)))
        self.assertEqual(len({i for values in selection.values() for i in values}), 12)
        record = {
            "spec": {},
            "lengths": lengths,
            "results": data,
            "digest": p.digest(data),
            "sites": selection,
        }
        with patch.object(p, "spec", return_value={}):
            p.validate(record)
            from prefix_report import mapping

            text = "\n".join(mapping(record))
            self.assertIn("| Arithmetic | 4 | 0.50000 |", text)
            self.assertIn("| selected | +1.85000 | +0.00000 |", text)
            data["map"]["1"].pop()
            self.assertRaises(ValueError, p.validate, record)


class Fit(unittest.TestCase):
    def test_loss(self):
        import prefix_fit as f

        torch.manual_seed(9)
        target = torch.randn(2, 2, 2, 3, 7)
        student = torch.randn_like(target, requires_grad=True)
        valid = torch.tensor([[[True, True, False]] * 2] * 2)
        base = f.objective(student, target, valid, 0.0)
        enhanced = f.objective(student, target, valid, 4.0)
        self.assertGreater(enhanced, base)
        self.assertEqual(float(f.objective(target, target, valid, 4.0)), 0)
        # Independent posterior KL uses the premise axis of a joint distribution.
        p_ref = target.softmax(-1)
        p_hat = student.softmax(-1)
        posterior = (
            (p_ref * (p_ref.log().log_softmax(2) - p_hat.log().log_softmax(2)))
            .sum(-1)
            .mean(2)
        )
        self.assertTrue(
            torch.allclose(enhanced - base, 4 * posterior[valid].mean(), atol=1e-6)
        )
        enhanced.backward()
        self.assertTrue(student.grad.isfinite().all())
        self.assertEqual(student.grad[:, :, :, 2].abs().max(), 0)
        self.assertRaises(ValueError, f.objective, student, target, ~valid & valid, 1)

    def test_training_and_save(self):
        import prefix_fit as f

        small, parent = tiny()
        params = fingerprint(small.model)
        small.model.requires_grad_(False)
        ids = p.encode([[3, 34], [6, 3, 34]], [[4] * 22, [3] * 9], 0, "cpu")
        with torch.no_grad():
            target = p.logits(parent, ids)
            groups = [(ids, target, p.focus(target.softmax(-1), ids[1]))]
        modules = [l.mlp.down_proj for l in p.layers_of(small)]
        with patch.dict(f.SETTINGS, rank=2):
            fitted, history = f.learn(modules, small, groups, 4.0)
        self.assertEqual(len(history), f.SETTINGS["epochs"])
        self.assertEqual(params, fingerprint(small.model))
        results = []
        f.apply_and_save(
            modules, fitted, small, groups, lambda x, y: results.append((x, y))
        )
        self.assertNotEqual(results[0][0]["digest"], results[0][1]["digest"])
        self.assertEqual(params, fingerprint(small.model))

        def failed(a, b):
            raise OSError("mock error")

        self.assertRaises(
            OSError, f.apply_and_save, modules, fitted, small, groups, failed
        )
        self.assertEqual(params, fingerprint(small.model))


class Deployment(unittest.TestCase):
    def test_registered_arms(self):
        import live_reserve as l
        import prefix_deploy as d

        jobs = list(d.jobs())
        self.assertEqual(len(jobs), 12)
        for arm in d.fit.ARMS:
            role = "prefix-" + arm
            self.assertEqual(l.STUDENTS[role], d.fit.name(arm))
            self.assertRaises(ValueError, l.path, role, "ordinary")
            export, short, long = list(d.jobs([arm]))
            self.assertIn(d.fit.DONE, export.requires)
            self.assertIn(export.marker, short.requires)
            self.assertIn(short.marker, long.requires)
            self.assertIn(l.path("teacher", "ordinary"), long.requires)
            self.assertIn(l.path("small", "reserve"), long.requires)
            self.assertEqual(long.marker, l.path(role, "reserve"))

    def test_results_are_paired(self):
        import prefix_report as report

        first = [[0.2, 0.3, 0.4, 0.1], [0.7, 0.6, 0.9, 0.3]]
        second = [[0.1, 0.5, 0.4, 0.1], [0.8, 0.7, 0.9, 0.3]]
        values = report.metrics(first, second)
        self.assertEqual(values[:3], ["0.45000", "0.60000", "0.65000"])
        self.assertEqual(values[4], 1)
        self.assertRaises(ValueError, report.metrics, first, second[:1])


class JointEffect(unittest.TestCase):
    def test_logit_combination(self):
        import prefix_interactions as j

        a = torch.tensor([1.0, 0.0, 3.0])
        self.assertTrue(torch.equal(j.combine(a, [a + 1, a + 3]), a + 4))
        self.assertRaises(ValueError, j.combine, a, [])
        self.assertEqual(len(j.fresh()), 32)
        # Putting the same offset on every token leaves its probability unchanged.
        prob = a.expand(2, 2, 2, 4, 3)
        self.assertEqual(
            j.discrepancy(prob, prob + 4, torch.ones((2, 2, 4), dtype=torch.bool)),
            [0.0, 0.0],
        )

    def test_direction_and_rollback(self):
        import prefix_interactions as j

        small, parent = tiny()
        before = [fingerprint(e.model) for e in (small, parent)]
        batch = p.encode([[2, 34], [6, 3, 34]], [[4] * 22, [3] * 9], 0, "cpu")
        with torch.inference_mode():
            results = j.experiment(small, parent, batch, {"one": [0], "all": [0, 1, 2]})
        one = j.gains(results["one"][0])
        self.assertAlmostEqual(one[3], 0.0, 6)
        self.assertAlmostEqual(one[4], 0.0, 6)
        start, _, _, actual, _, reverse = results["all"][0]
        self.assertEqual(actual, 0)
        self.assertEqual(start, reverse)
        self.assertEqual(before, [fingerprint(e.model) for e in (small, parent)])


class Integration(unittest.TestCase):
    def test_physical_checkpoints(self):
        import tempfile
        from pathlib import Path

        import prefix_fit as f
        from inquiry import write
        from width_study import read

        parent_source, parent = tiny()
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)

            def save_model(engine, where):
                write(
                    where / "export.json",
                    {
                        "digest": fingerprint(engine.model),
                        "parameters": sum(w.numel() for w in engine.model.parameters()),
                        "bytes": sum(
                            w.numel() * w.element_size()
                            for w in engine.model.parameters()
                        ),
                    },
                )
                torch.save(engine.model.state_dict(), where / "check.pt")

            def reload(name):
                other, _ = tiny()
                other.model.load_state_dict(
                    torch.load(root / name / "check.pt", weights_only=True)
                )
                return other, fingerprint(other.model)

            save_model(parent_source, root / p.drift.SOURCE)
            cfg = {
                "source": fingerprint(parent_source.model),
                "reference": fingerprint(parent.model),
            }
            metadata = {
                "spec": cfg,
                "digest": "test",
                "sites": {"selected": [0, 1], "weak": [1, 2], "random": [0, 2]},
            }
            write(root / "effects.json", metadata)
            batch = p.encode([[3, 34], [6, 3, 34]], [[4] * 22, [3] * 9], 0, "cpu")
            with (
                patch.object(f, "LAB", root),
                patch.object(f, "DONE", root / "done.json"),
                patch.object(p, "DONE", root / "effects.json"),
                patch.object(p, "spec", return_value=cfg),
                patch.object(p, "validate", return_value=metadata),
                patch.object(p, "BATCH", 1),
                patch.object(p, "questions", return_value=[1, 2]),
                patch.object(p, "batches", return_value=[(batch, [22, 9])]),
                patch.object(p, "load", return_value=(parent_source, parent)),
                patch.object(f, "store", side_effect=save_model),
                patch.object(f, "load_checked", side_effect=reload),
                patch.dict(f.SETTINGS, rank=2, epochs=1),
            ):
                f.run()
                for arm in f.ARMS:
                    self.assertNotEqual(f.verified(arm), cfg["source"])
                f.run()
                target = f.folder("paired") / "study.json"
                data = read(target)
                data["targets"] = "stale"
                write(target, data)
                self.assertRaises(ValueError, f.verified, "paired")


class ContrastTests(unittest.TestCase):
    def test_per_pair_joint_gains(self):
        from prefix_report import contrasts

        old = [[0.2, 0.3, 0.4, 0.1]] * 4
        scores = [
            [0.1, 0.3, 0.3, 0.1],
            [0.1, 0.3, 0.4, 0.1],
            [0.2, 0.3, 0.5, 0.1],
            [0.3, 0.3, 0.3, 0.1],
        ]
        out = contrasts(old, {"paired": scores, "alternative": old})
        self.assertIn("| paired | 1 | 1 | 1 | 1 |", out)
        self.assertIn("| alternative | 0 | 0 | 0 | 4 |", out)
        scores[0][3] = 0.2
        self.assertRaises(ValueError, contrasts, old, {"paired": scores})
