import unittest

import torch

import contrast_width as c


class PreserveContrast(unittest.TestCase):
    def test_pairing_uses_identical_points(self):
        q = [[7], [6, 1], [2], [4, 5, 8]]
        work = [[], [9], [9] * 5, [9] * 96]
        ids, ends = c.coordinates(q, work, 0, "cpu")
        self.assertEqual(len(ends), 16)
        self.assertEqual(len(ids[0]), 99)
        for i in range(16):
            self.assertEqual(ends[i, -1] + 1, len(q[i % 4]) + len(work[i // 4]))
            self.assertEqual(
                ids[i, : ends[i, -1] + 1].tolist(), q[i % 4] + work[i // 4]
            )
        # A signal constant within a pair changes only in the unrelated control.
        values = (
            torch.tensor([8.0, 8.0, 2.0, 2.0] * 4).reshape(16, 1, 1).expand(-1, 99, 1)
        )
        matched, unrelated = c.differences(values, ends)
        self.assertEqual(len(matched), (1 + 2 + 3 + 25) * 2)
        self.assertTrue((matched == 0).all())
        self.assertTrue((unrelated == 6).all())
        values = (
            torch.tensor([3.0, 1.0, 3.0, 1.0] * 4).reshape(16, 1, 1).expand(-1, 99, 1)
        )
        a, b = c.differences(values, ends)
        self.assertTrue((a == 2).all() and (b == 0).all())
        self.assertRaises(ValueError, c.coordinates, [q[0]] * 4, work, 0, "cpu")
        self.assertRaises(ValueError, c.coordinates, q, [[35]] * 4, 0, "cpu")

    def test_equal_energy(self):
        gram = torch.eye(4)
        d = torch.diag(torch.tensor([0.0, 2.0, 5.0, 3.0]))
        for scale in (1e-4, 1e4):
            x = c.combine(gram, d * scale)
            torch.testing.assert_close(x - gram, d / 10.0)
            self.assertAlmostEqual(x.trace(), 5)
        self.assertRaises(ValueError, c.combine, gram, d * 0)
        self.assertRaises(ValueError, c.combine, gram, d[:3])

    def test_separation(self):
        cases = [
            c.w.questions("fit"),
            c.w.questions("check"),
            *(c.cases(s) for s in c.SEEDS),
        ]
        self.assertEqual(len({q.prompt for section in cases for q in section}), 224)
        c.validate_pairs(cases[0])
        self.assertRaises(ValueError, c.validate_pairs, [cases[0][0]] * 4)
        self.assertIn(c.w.done(c.REFERENCE), c.job().requires)

    def test_deployments_require_real_files(self):
        import live_reserve as live
        import trace_deploy as deploy

        tasks = list(live.trials((k, "reserve") for k in live.NARROW))
        self.assertEqual(len(tasks), 3)
        for (role, arm), trial in zip(live.NARROW.items(), tasks, strict=True):
            self.assertEqual(live.STUDENTS[role], c.w.name(arm))
            self.assertIn(c.MARKER, trial.requires)
            self.assertIn(live.path("teacher", "ordinary"), trial.requires)
            self.assertIn(live.path("core", "reserve"), trial.requires)
            self.assertIn(deploy.tool.done(deploy.tag(arm)), trial.requires)
            self.assertRaises(ValueError, live.path, role, "ordinary")

    def test_paired_change_respects_sign_and_panels(self):
        import contrast_report as report

        before = [[0.25, 0, 0, 1]] * 32
        after = [[0, 0, 0, 1]] * 16 + [[0.5, 0, 0, 1]] * 16
        self.assertEqual(
            report.paired_change(before, after)[:4],
            (16, "-25.000", "+25.000", "+0.000"),
        )
        self.assertRaises(ValueError, report.paired_change, before, after[:-1])
        after[3] = [1, 1, 1, 0]
        self.assertRaises(ValueError, report.paired_change, before, after)

    def test_joint_check_four_depths(self):
        import long_routes as lr
        from bit_cpu_report import joint_grid

        qs = lr.panel(lr.FINAL)
        levels = (2, 4, 5, 6)
        all_right = joint_grid([True] * len(qs), qs, levels)
        self.assertEqual(tuple(map(len, all_right)), (1728, 432))
        single_start = [i % 3 == 0 for i in range(len(qs))]
        self.assertEqual(joint_grid(single_start, qs, levels), (set(), set()))
        self.assertRaises(ValueError, joint_grid, single_start, qs, (2, 4, 6, 5))
        self.assertRaises(ValueError, joint_grid, single_start[:-1], qs, levels)

    def test_controlled_benchmark(self):
        import residual_bench as b

        meta = b.setup({"a": "1", "b": "2"})
        self.assertEqual(meta["sequence"], ["a", "b", "b", "a"])
        self.assertRaises(ValueError, b.setup, {"a": "1", "b": "1"})
        rows = [
            {
                "file": k,
                "input": "prompt",
                "seconds": 1,
                "peak": 2300,
                "count": 20,
                "generated": b.LIMIT,
            }
            for k in meta["sequence"]
        ]

        def record():
            return {"rows": rows, "digest": b.digest(rows), "spec": meta}

        self.assertEqual(b.checked(record(), meta), rows)
        rows[3]["input"] = "changed"
        self.assertRaises(ValueError, b.checked, record(), meta)
        rows.pop()
        self.assertRaises(ValueError, b.checked, record(), meta)

    def test_route_intervals_group_by_table(self):
        import contrast_report as r
        import long_routes as lr

        qs = lr.panel(lr.FINAL)
        ids = {q.uid for q in qs}
        self.assertEqual(r.route_change(qs, set(), ids)[:5], (0, 0, 288, 24, "+100.00"))
        self.assertEqual(r.route_change(qs, ids, set())[:5], (0, 288, 0, 0, "-100.00"))
        self.assertRaises(ValueError, r.route_change, qs, ids, {"absent"})
