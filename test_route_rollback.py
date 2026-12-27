"""Guard the projection search against answer leakage and failed reversions."""

import unittest
from unittest.mock import patch

import torch

import route_rollback as study


class RollbackChecks(unittest.TestCase):
    def test_no_selection_from_replication_or_test(self):
        layers = list(range(16, 22))
        data = {str(i): [[0.0, 0.0, 1.0, 0.0]] * 12 for i in layers}
        data["16"] = [[10.0, 1.0, 4.0, -5.0]] * 12
        data["17"] = [[0.0, 0.0, 0.1, 0.0]] * 12
        data["18"] = [[-1.0, 0.0, 3.0, 0.0]] * 12
        chosen = study.select(layers, data)
        self.assertEqual(chosen["selected"], 18)
        self.assertEqual(chosen["weak"], 17)
        self.assertEqual(len(set(chosen.values())), 3)
        self.assertEqual(study.select(layers, data), chosen)
        data["18"] *= 2
        with self.assertRaises(ValueError):
            study.select(layers, data)
        with self.assertRaises(ValueError):
            next(study.batches(None, study.TEST, "cpu"))

    def test_includes_strongest_rival_even_when_gold_is_top(self):
        z = torch.tensor([[4.0, 1.0, -1.0], [2.0, 1.0, 4.0], [2.0, 4.0, 4.0]] * 4)
        y = torch.tensor([0, 1, 2] * 4)
        self.assertTrue(torch.equal(study.margin(z, y), torch.zeros(1, 4)))
        with self.assertRaises(ValueError):
            study.margin(z[:-1], y[:-1])

    def test_matching_outputs_and_actual_weights(self):
        def projections():
            return tuple(torch.nn.Linear(7, 14, bias=False) for _ in range(2))

        src, dst = [projections()], [projections()]
        weights = [p.weight for p in dst[0]]
        x = torch.randn(24, 7)
        labels = torch.arange(24) % 14

        def forward(model, inputs):
            return sum(p(inputs) for p in dst[0])

        before = forward(None, x)
        expected = study.margin(sum(p(x) for p in src[0]), labels) - study.margin(
            before, labels
        )
        with (
            patch.object(study, "batches", return_value=[(x, labels)]),
            patch.object(study, "logits", side_effect=forward),
        ):
            result = study.scan(unittest.mock.Mock(), dst, src, [0], study.REP)
        self.assertEqual(result["0"], expected.tolist())
        self.assertTrue(torch.equal(before, forward(None, x)))
        self.assertTrue(
            all(
                p.weight is old and not p._forward_hooks
                for p, old in zip(dst[0], weights, strict=True)
            )
        )

    def test_dependencies(self):
        job = study.job()
        self.assertEqual(
            set(job.requires), {study.marker(study.SEED, a) for a in ("base", "mapped")}
        )
        self.assertEqual(job.marker, study.DONE)

    def test_report_preserves_freeze_and_use_of_all_sets(self):
        from rollback_report import TITLES, compare, validate

        spec = {
            "layers": list(range(16, 22)),
            "sources": {"base": "base", "mapped": "mapped"},
        }
        raw = {str(i): [[0.0, 0.0, float(i - 16), 0.0]] * 12 for i in spec["layers"]}
        locked = {"spec": spec, "map": raw, "arms": study.select(spec["layers"], raw)}
        d = {
            "selection": study.digest(locked),
            "models": {a: a for a in TITLES},
            "rep": {str(i): [[0.0] * 4] * 16 for i in locked["arms"].values()},
        }
        with patch("rollback_report.meta", return_value=spec):
            self.assertEqual(validate(locked, d), d["models"])
            with self.assertRaises(ValueError):
                validate(locked, dict(d, models=dict(d["models"], base="wrong")))
            with self.assertRaises(ValueError):
                validate(locked, dict(d, rep={}))
            locked["arms"]["selected"] = 16
            with self.assertRaises(ValueError):
                validate(locked, d)
        whole = {(i, j) for i in range(32) for j in range(3)}
        self.assertEqual(
            compare(whole, set()), (96, 0, "+100.00", "+100.00 to +100.00")
        )
        with self.assertRaises(ValueError):
            compare({(32, 0)}, whole)
