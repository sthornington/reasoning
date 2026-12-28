import unittest

import torch

import trajectory_prompt as p


class Prompt(unittest.TestCase):
    def test_paired_differences(self):
        ref, match = {}, {}
        for i, a in enumerate(p.ADVICE):
            for j, w in enumerate(p.WORDING):
                for k, s in enumerate(p.STAGE):
                    name = f"{a} {w} {s}"
                    energy = [3 + n + k for n in range(32)]
                    ref[name] = [
                        [v * (4 + 3 * i + 2 * j - k) ** 2 for v in energy],
                        energy,
                    ]
                    match[name] = [energy, energy]
        for result, expected in zip(
            p.factor_effects(ref, match), (-1, 2, 3), strict=True
        ):
            for v in result:
                self.assertAlmostEqual(v, expected)
        for cell, value in ref.items():
            value[0] = [4] * 32
            match[cell][0] = [1] * 32
        self.assertLess(p.factor_effects(ref, match)[0][0], 0)
        self.assertEqual(p.factor_effects(ref, match, shared=True), [(0, 0, 0)] * 3)
        ref[name][1] = [100] * 32
        self.assertRaises(ValueError, p.factor_effects, ref, match)

    def test_panels(self):
        rows = p.panel()
        self.assertEqual(len(rows), 64)
        self.assertTrue(all(a != b for a, b, _ in rows))
        batch = [[1, i + 50, 34, 35, 6566, 1058] for i in range(128)]
        batch[0].insert(1, 13)
        seq, points = p.batch(batch, 0, "cpu")
        phases = p.split([seq[points].view(256, 1)])
        self.assertEqual(len(phases), 4)
        for label, (v,) in phases.items():
            self.assertTrue((v == (34 if label.endswith("Open") else 1058)).all())
        groups = p.split([torch.arange(256)])
        self.assertEqual(groups["Familiar Closed"][0].tolist(), list(range(128, 192)))
        self.assertEqual(groups["Alternate Open"][0].tolist(), list(range(64, 128)))
        self.assertRaises(ValueError, p.batch, batch[:-1], 0, "cpu")

    def test_complete_conditions(self):
        for n in p.t.WIDTHS:
            arms = p.t.keys(n)
            data = {
                k: {
                    f"{a} {w} {s}": [[2.0] * 32, [1.0] * 32]
                    for a in p.ADVICE
                    for w in p.WORDING
                    for s in p.STAGE
                }
                for k in arms
            }
            p.validate(data, n)
            del data[arms[0]]["Short Familiar Open"]
            self.assertRaises(ValueError, p.validate, data, n)
