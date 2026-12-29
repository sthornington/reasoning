"""Check the protected extension, matched controls, intervention and followups."""

import copy
import unittest
from types import SimpleNamespace

import campaign
import rule_cross_summary as cross
import rule_repair as m
import rule_repair_report as report
import rule_spectrum as spectrum


class Repair(unittest.TestCase):
    def test_new_successes_cannot_replace_original_ones(self):
        teacher, base, parent, edit = "teacher", m.r.BASE, m.n.PARENT, m.FULL

        def record(hits, groups):
            return {
                "logic": {"hits": hits, "groups": set()},
                "riddle": {"hits": set(), "groups": groups},
            }

        puzzles = {
            teacher: record({1, 2, 3}, set()),
            base: record({1, 2}, set()),
            parent: record({1, 3}, {"a", "b"}),
            edit: record({2, 3, 4}, {"b", "c"}),
        }
        searches = {base: {1, 2}, edit: {2, 3}}
        self.assertEqual(
            report.shared(puzzles, searches, edit), [2, 1, 1, 1, 1, 0, 2, 1, 2, 1]
        )
        self.assertEqual(report.conservation(puzzles), [])

    def test_rank_distortion_and_case_changes(self):
        import torch

        diag = torch.diag(torch.arange(8, 0, -1, dtype=torch.float16))
        eye = torch.eye(8, dtype=torch.float16)
        full = (diag, eye)
        half = (diag[:4], eye[:, :4])
        item = spectrum.measure(full, full, half)
        self.assertAlmostEqual(item[-1], 30 / 204)
        self.assertAlmostEqual(item[0], 64 / 204)
        self.assertAlmostEqual(item[1], 113 / 204)
        data = {
            k: {"large": 200, "small": 120, "rows": [item] * 4}
            for k in spectrum.STUDENTS
        }
        spectrum.validate(data)
        item[-1] += 0.03
        self.assertRaises(ValueError, spectrum.validate, data)
        self.assertRaises(ValueError, spectrum.measure, half, full, half)
        self.assertEqual(
            spectrum.rank_changes({1, 2, 3}, {2, 3, 4}, {1, 2}),
            [3, 3, 2, 1, 1, 0, 1],
        )

    def test_paired_losses_and_displaced_successes(self):
        base, parent = {1, 2, 3, 4, 5}, {1, 6}
        new, mirror = {2, 3, 6}, {1, 3, 4, 7}
        self.assertEqual(
            cross.control(base, parent, new, mirror), [4, 1, 1, 1, 1, 2, 3]
        )
        self.assertEqual(
            cross.counts(base, parent, new, {1, 2, 6, 7}),
            [3, 2, 3, 1, 4, 2, 1, 4, 2, 2, 1, 1],
        )
        self.assertRaises(ValueError, cross.from_file, m.r.BASE, "deliberating")
        self.assertRaises(ValueError, cross.energy, [], m.n.FULL)
        a, b = report.parts([1, 1, 0, -1, 0, -1, 1, 1] * 12)
        self.assertEqual(report.effect(a, b), [24, 24, 24, 24, "+0.000"])
        self.assertRaises(ValueError, report.effect, a, b[:-1])
        self.assertRaises(ValueError, report.parts, a)

    def test_repair_and_controls(self):
        import torch

        rng = torch.Generator().manual_seed(7474)

        def sample(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.double)

        pair = sample(8, 60).half(), sample(32, 8).half()
        tools = sample(17, 60)
        tools[-3:] = tools[:3]
        work = sample(23, 60)
        files, stats = m.fit(pair, tools, work)
        fixed, _ = m.n.project(pair, tools)
        self.assertEqual(set(files), set(m.RANKS))
        ref = m.n.residuals(work, pair, {**fixed, **files})
        for k, control in m.CONTROLS.items():
            self.assertAlmostEqual(
                stats[k]["distance"], stats[control]["distance"], places=10
            )
            self.assertLess(ref[k][1], ref[control][1])
            for key in (k, control):
                self.assertEqual(files[key][0].shape, (m.RANKS[k], 60))
                self.assertLess(stats[key]["response"], 1e-5)
                self.assertEqual(stats[key]["dimension"], 14)
                self.assertTrue(all(x.is_contiguous() for x in files[key]))
            torch.testing.assert_close(
                m.n.operator_parts(files[k]),
                m.n.operator_parts(files[control]),
                rtol=0.002,
                atol=0.0002,
            )
        self.assertLess(ref[m.FULL][1], ref[m.n.FULL][1])
        # Independent primal solve under an exact orthogonality constraint.
        null = torch.linalg.svd(tools, full_matrices=True).Vh[14:].T
        x = work / work.norm(dim=1, keepdim=True)
        z = x @ null
        ridge = m.RIDGE * z.square().sum() / len(work)
        original = pair[1].double() @ pair[0].double()
        loss = x @ original.T - z @ (original @ null).T
        delta = torch.linalg.solve(
            z.T @ z + ridge * torch.eye(z.size(1), dtype=z.dtype), z.T @ loss
        )
        expected = (original @ null + delta.T) @ null.T
        a, c = files[m.FULL]
        self.assertLess(
            float((expected - c.double() @ a.double()).norm() / expected.norm()), 0.001
        )
        for key, field, val in [
            (m.FULL, "work", 0),
            (m.FLIP, "response", 0.1),
            (m.HALF, "error", float("nan")),
            (m.SMALL_FLIP, "distance", 10000),
        ]:
            bad = copy.deepcopy(stats)
            bad[key][field] = val
            self.assertRaises(ValueError, m.verify, bad)
        for t, w in [
            (tools, work * 0),
            (tools, tools),
            (tools * float("nan"), work),
            (tools[:, :56], work),
        ]:
            self.assertRaises(ValueError, m.fit, pair, t, w)

    def test_distinguishing_position_and_prefix(self):
        pair = [
            ([5, 34], [3, 4, 8, 35, 7, 21, 2]),
            ([6, 7, 34], [9, 9, 1, 8, 35, 7, 22, 2]),
        ]
        (ids, (rows, pos)), labels = m.batch(
            SimpleNamespace(pad_token_id=0), [pair], "cpu"
        )
        self.assertEqual(labels.tolist(), [[21, 22], [22, 21]])
        self.assertEqual(rows.tolist(), [0] * 4 + [1] * 4)
        self.assertEqual(pos.tolist(), [1, 2, 4, 6, 2, 4, 6, 8])
        self.assertEqual(ids[rows[3::4], pos[3::4]].tolist(), [7, 7])
        self.assertRaises(ValueError, m.positions, pair[:1])
        self.assertRaises(ValueError, m.positions, [pair[0]] * 2)

    def test_change_only_requested_position_and_rollback(self):
        import torch

        modules = [torch.nn.Linear(4, 4) for _ in range(2)]
        body = SimpleNamespace(
            layers=[
                SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))
                for layer in modules
            ]
        )
        rows = torch.tensor([0] * 4 + [1] * 4)
        pos = torch.tensor([0, 1, 2, 4, 0, 1, 2, 3])
        payload = (None, (rows, pos))
        main = [(torch.eye(4), torch.eye(4))] * 2
        alternate = [(torch.eye(4), -torch.eye(4))] * 2
        x = torch.arange(40).reshape(2, 5, 4).float()
        before = [t(x) for t in modules]
        with m.f.install(body, [0, 1], main):
            usual = [t(x) for t in modules]
        with m.f.install(body, [0, 1], alternate):
            changed = modules[0](x)
        with m.interventions(body, payload, [0, 1], main, alternate, 0):
            expected = usual[0].clone()
            expected[[0, 1], [4, 3]] = changed[[0, 1], [4, 3]]
            self.assertTrue(torch.equal(modules[0](x), expected))
            self.assertTrue(torch.equal(modules[1](x), usual[1]))
        self.assertTrue(
            all(torch.equal(t(x), x0) for t, x0 in zip(modules, before, strict=True))
        )

    def test_downstream_and_no_evaluation_dependency(self):
        tasks = list(campaign.plan())
        self.assertEqual(len({j.marker for j in tasks}), len(tasks))
        job = m.job()
        self.assertEqual(tasks.count(job), 1)
        self.assertIn(m.n.DONE, job.requires)
        self.assertNotIn(m.r.marker("teacher"), job.requires)
        self.assertNotIn(m.n.work.REFERENCE, job.requires)
        for k in m.RANKS:
            self.assertEqual(m.f.marker(k), job.marker)
            self.assertIn(k, m.r.rm.WORK_FILES)
            after = [j for j in tasks if j.key.endswith("-" + k)]
            self.assertEqual(len(after), 11)
            self.assertIn("command-replay-" + k, {t.key for t in after})
            self.assertIn("command-starts-" + k, {t.key for t in after})
            self.assertTrue(all(tasks.index(j) > tasks.index(job) for j in after))
