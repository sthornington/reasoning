import unittest
from unittest.mock import patch

import torch

import route_protect as rp


class ProjectionChecks(unittest.TestCase):
    def test_basis_preservation_and_controls(self):
        rng = torch.Generator().manual_seed(419)
        x = torch.randn(25, 12, generator=rng)
        q = rp.basis(x, 4)
        self.assertTrue(torch.allclose(q.T @ q, torch.eye(4), atol=1e-5))
        control = torch.linalg.qr(torch.randn(12, 4, generator=rng)).Q
        a, b = torch.randn(2, 10, 12, generator=rng)
        updates = {k: rp.modify(a, b, q, control, k) - a for k in rp.ARMS}
        self.assertLess((updates["protect"] @ q).abs().max().item(), 2e-6)
        self.assertLess((updates["random"] @ control).abs().max().item(), 2e-6)
        self.assertGreater((updates["random"] @ q).norm().item(), 0.1)
        self.assertTrue(
            torch.allclose(updates["scale"].norm(), updates["protect"].norm())
        )
        with self.assertRaises(ValueError):
            rp.basis(torch.ones_like(x), 4)
        with self.assertRaises(ValueError):
            rp.capture(None, None, None, "test")

    def test_real_projection_reversible_even_on_error(self):
        def model():
            return [
                (torch.nn.Linear(10, 6, bias=False), torch.nn.Linear(10, 4, bias=False))
            ]

        source, target = model(), model()
        original = [p.weight for p in target[0]]
        x = {0: torch.randn(14, 10)}
        y = {0: torch.randn(15, 10)}
        for k in rp.ARMS:
            with (
                patch.object(rp, "RANK", 4),
                self.assertRaisesRegex(ValueError, "interrupt"),
                rp.changed(source, target, [0], x, y, k) as results,
            ):
                self.assertEqual(len(results), 2)
                self.assertIsNot(target[0][0].weight, original[0])
                raise ValueError("interrupt")
            for module, weight in zip(target[0], original, strict=True):
                self.assertIs(module.weight, weight)

    def test_report_rejects_substitution_or_missing_replicates(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import route_protect_report as report

        cfg = {
            "arm": "protect",
            "sources": {"base": "a", "weak": "b"},
            "snapshots": {m: m for m in rp.MODES},
            "layers": list(range(4, 10)),
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(report, "spec", return_value=cfg),
            patch.object(report, "BASE", Path(tmp)),
            patch.object(report, "OUT", Path(tmp)),
            patch.object(rp, "BASE", Path(tmp)),
        ):
            f = Path(tmp) / "protect"
            rp.write(f / "inputs.json", cfg)
            rp.write(f / "fingerprint.json", "c")
            runs = {}
            for m in rp.MODES:
                d = {"digest": m, "rows": []}
                rp.write(Path(tmp) / rp.public(rp.name("protect")) / (m + ".json"), d)
                runs[m] = rp.digest(d)
            for n in (12, 11):
                d = {"spec": cfg, "model": "c", "ratios": [[0.5, 0.25, 0.375]] * n}
                rp.write(f / "weights.json", d)
                rp.write(rp.done("protect"), {"weights": rp.digest(d), "public": runs})
                if n == 12:
                    self.assertEqual(
                        report.validate("protect"), ("c", [0.5, 0.25, 0.375])
                    )
                    rp.write(f / "fingerprint.json", "x")
                    with self.assertRaises(ValueError):
                        report.validate("protect")
                    rp.write(f / "fingerprint.json", "c")
                else:
                    with self.assertRaises(ValueError):
                        report.validate("protect")
