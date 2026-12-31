import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_branch_report as report

audit, p = report.audit, report.parts


class Parts(unittest.TestCase):
    def test_stored_controls(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "states"
            rows = [[i] + [0.0] * 10 for i in range(5)]
            controls = {key: [v] for key, v in zip(p.earlier.RULES, rows, strict=True)}
            block = bytes(p.STATE)
            f.write_bytes(
                block
                + b"".join(
                    p.SCORE.pack(*r) + (block if i % 2 == 0 else b"")
                    for i, r in enumerate(rows[1:])
                )
                + bytes(8)
            )
            vals, e = p.validate(f, rows, controls, 1)
            self.assertEqual(e, 0.0)
            self.assertEqual(vals["base zero"], rows[1:2])
            self.assertEqual(vals["adapter double"], rows[4:])
            self.assertEqual(audit.layout().itemsize, p.STRIDE)
            controls["fixed zero"] = controls["double"]
            with self.assertRaises(ValueError):
                p.validate(f, rows, controls, 1)

    def test_audit(self):
        import numpy as np

        states = {}
        left = np.array([[1, 2, 0], [3, 1, 0]], dtype="d")
        right = np.array([[2, 1], [0, 2], [1, 3]], dtype="d")
        for i, k in enumerate(("original", "zero", "double")):
            x = np.arange(6, dtype="d").reshape(2, 3) + i
            adapter = (x @ left.T) @ right.T / 4
            states[k] = {
                "feature": x,
                "base": x * 2,
                "adapter": adapter,
                "input": x + 1,
                "out": adapter + 3 * x + 1,
            }
        self.assertEqual(
            audit.verify(audit.audit(states, left, right, 0.25))["zero"][0], 0
        )
        with self.assertRaises(ValueError):
            audit.verify(audit.audit(states, left, right, 0.5))
        states["double"]["out"][0, 0] += 1
        with self.assertRaises(ValueError):
            audit.audit(states, left, right, 0.25)

    def test_attribution_rule(self):
        def pair(m, s):
            return [0, 0, 0, 0, m // 2, m - m // 2, s]

        sets = {
            "normal": pair(100, 40),
            "both": pair(180, 0),
            "base": pair(160, 10),
            "adapter": pair(159, 11),
        }
        self.assertEqual(report.verdict(sets), "base")
        sets["adapter"] = pair(159, 10)
        self.assertEqual(report.verdict(sets), "unresolved")
        sets["adapter"] = pair(161, 9)
        self.assertEqual(report.verdict(sets), "adapter")
        sets["both"] = pair(200, 0)
        self.assertEqual(report.verdict(sets), "unresolved")

    def test_independent_jobs(self):
        jobs = [job(k) for job in (p.job, audit.job) for k in audit.PANELS]
        self.assertEqual(len({x.marker for x in jobs}), 4)
        self.assertEqual(
            [j.requires[0] for j in jobs[2:]], [j.marker for j in jobs[:2]]
        )
