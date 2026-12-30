from unittest import TestCase

import dense_offset_cut as cut
import dense_offset_map as m
import dense_offset_report as report
import dense_offset_trial as trial


class OffsetMap(TestCase):
    def test_sign_correct_for_no_first(self):
        top = [m.NO, m.YES] * 3 + [557] * 6
        # NO minus YES is +1 on NO examples, -5 on YES examples.
        probes = [[[1, -5] * 3 + [0] * 6, [True] * 12, top]]
        m.validate(probes, 1)
        self.assertEqual(m.metrics(probes), (3, 3, 3, 3, 2, 3))
        top[0] = m.YES
        with self.assertRaises(ValueError):
            m.validate(probes, 1)

    def test_selection_uses_signed_preference_and_deterministic_ties(self):
        self.assertEqual(m.select([-2, 1, 1, -0.1, 0.1]), [1, 3])
        self.assertEqual(m.select([-9, -1, -3]), [1, 2])
        self.assertEqual(m.select([0, 0, 0]), [0, 1])
        for data in ([1], [2, float("nan")]):
            with self.assertRaises(ValueError):
                m.select(data)

    def test_substitution_and_rollback_at_every_position(self):
        import torch

        proj = torch.nn.Linear(3, 2, bias=False)
        x = torch.arange(18.0).view(2, 3, 3)
        alt = torch.arange(6.0).view(2, 3)
        original = proj(x).detach()

        def test():
            return [proj(x), proj(x * 2)]

        a, b = m.substitute(proj, alt, test)
        self.assertTrue(torch.equal(a, x @ alt.T))
        self.assertTrue(torch.equal(b, x @ alt.T * 2))
        self.assertTrue(torch.equal(proj(x), original))

        def fail():
            proj(x)
            raise RuntimeError("injected")

        with self.assertRaises(RuntimeError):
            m.substitute(proj, alt, fail)
        with self.assertRaises(ValueError):
            m.substitute(proj, alt, lambda: [None])
        self.assertTrue(torch.equal(proj(x), original))

    def test_discovery_requires_both_exports(self):
        self.assertEqual(m.job().requires, tuple(map(m.e.marker, m.f.CUTS)))
        self.assertEqual(m.job().marker, m.DONE)
        for layout in m.f.CUTS:
            self.assertIn(m.DONE, cut.job(layout).requires)


class OffsetCut(TestCase):
    def test_rotation_preserves_differences_in_shared_groups(self):
        import torch

        ids = [0, 2, 3]
        a = torch.tensor([[1.1, 1.0, 1.0, 0.95]])
        b = torch.tensor([[1.0, 1.0, 1.02, 0.98]])
        alt = cut.blend(a, b, ids, cut.CYCLE)
        self.assertTrue(torch.allclose(alt, torch.tensor([[1.13, 1.0, 0.9, 0.97]])))
        self.assertTrue(torch.equal(cut.blend(a, b, ids, cut.CHOSEN), b))
        self.assertTrue(torch.equal(cut.blend(a, b, ids, cut.REVERSE), a))
        for bad in ([0, 0], [0, 2], [1, 2, 3], [0, 4]):
            with self.assertRaises(ValueError):
                cut.blend(a, b, bad, cut.WEAK)

    def test_only_target_scale_bytes_can_change(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np

        a = SimpleNamespace(data=np.zeros(460, dtype=np.uint8))
        b = SimpleNamespace(data=a.data.copy())
        field = SimpleNamespace(data_offset=10, n_bytes=440)
        b.data[118:120] = 7
        b.data[338] = 1
        with patch.multiple(m.f, H=2, B=2):
            self.assertEqual(cut.compare_bytes(a, b, field, [0]), 2)
            for idx in (0, 9, 10, 117, 120, 228, 449, 450):
                b.data[idx] = 1
                with self.assertRaises(ValueError):
                    cut.compare_bytes(a, b, field, [0])
                b.data[idx] = 0

    def test_precision_cleanup_after_failure(self):
        import torch

        model = torch.nn.Linear(5, 3).bfloat16()
        before = model.weight.clone()
        with self.assertRaises(RuntimeError), cut.precision(model, cut.FP):
            self.assertEqual(model.weight.dtype, torch.float32)
            raise RuntimeError("injected")
        self.assertEqual(model.weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(model.weight, before))

    def test_discovery_thresholds_require_both_precisions_and_reverse(self):
        def probe(pref):
            return [[[-pref] * 12, [False] * 12, [1] * 12]]

        scores = {
            a: probe(z)
            for a, z in zip(
                (m.C, m.L, *cut.ARMS), (1, 3, 2, 1.2, 0.1, 2.7), strict=True
            )
        }
        self.assertTrue(cut.passed({cut.BF: scores, cut.FP: scores}))
        for arm, effect in [
            (cut.REVERSE, 3),
            (cut.CYCLE, 0),
            (cut.WEAK, 2.1),
            (m.L, 0),
        ]:
            self.assertFalse(
                cut.passed({cut.BF: scores, cut.FP: {**scores, arm: probe(effect)}})
            )


class OffsetDeployment(TestCase):
    def test_dependencies_and_modes(self):
        x = trial.study
        seen = set()
        for mode in (trial.v.TOOLS, trial.v.THINK):
            jobs = list(x.jobs(mode))
            self.assertEqual(len(jobs), 12)
            for item in jobs:
                driver, k, arm, chosen = item.command[-4:]
                self.assertEqual(driver, "dense_offset_trial.py")
                self.assertEqual(chosen, mode)
                self.assertEqual(item.marker, x.marker(k, arm, mode))
                self.assertIn(cut.marker(k), item.requires)
                for method in (m.e.OWN, m.e.MOVED):
                    self.assertIn(trial.prior.marker(k, method, mode), item.requires)
                if mode == trial.v.THINK:
                    self.assertIn(x.marker(k, trial.OWN, trial.v.TOOLS), item.requires)
                pos = x.ORDER.index(arm)
                if pos > 0:
                    prev = x.marker(k, x.ORDER[pos - 1], mode)
                    self.assertIn(prev, item.requires)
                    self.assertIn(prev, seen)
                seen.add(item.marker)
        self.assertEqual(len(seen), 24)

    def test_adapter_free_tools_and_reasoning_point_to_each_file(self):
        from unittest.mock import patch

        def config(name, mode, inputs=None):
            doc = {"model": name.split("/")[1], "mode": mode}
            if mode == trial.v.TOOLS:
                doc["adapter"] = None
            return doc

        x = trial.study
        files = {arm: {"sha256": arm} for arm in cut.ARMS}
        with (
            patch.object(trial.prior, "config", config),
            patch.object(trial, "read", return_value={"digest": "fit"}),
            patch.object(cut, "records", return_value={"files": files}),
            patch.object(trial, "checksum", return_value="checked"),
            patch.object(trial.static, "checksum", return_value="checked"),
        ):
            for arm in x.ORDER:
                name = x.key(m.L, arm)
                tools = x.config(name, trial.v.TOOLS)
                reason = x.config(name, trial.v.THINK)
                self.assertEqual(tools["model"], trial.REPLAY.get(arm, arm))
                self.assertEqual(tools["model"], reason["model"])
                self.assertIsNone(tools["adapter"])
                self.assertNotIn("adapter", reason)
                self.assertEqual(reason["mode"], trial.v.THINK)
                self.assertEqual(len(reason["references"]), 2)


class OffsetReport(TestCase):
    def test_reference_losses_include_either_starting_model(self):
        stats = report.matched(set("abcd"), set("acef"), set("ab"), set("bd"))
        self.assertEqual(stats, (4, 4, 2, 2, 2, 1, 2, 1))
        self.assertEqual(
            report.matched(set(), {"a"}, {"b"}, {"a"}), (1, 0, 0, 0, 1, 0, 0, 0)
        )

    def test_signed_shifts_distinguish_bias_and_discrimination(self):
        start = [[[1, -1] * 3 + [0] * 6, [True] * 12, [0] * 12]]
        changed = [[[-2, -6] * 3 + [0] * 6, [False] * 12, [0] * 12]]
        self.assertEqual(
            report.measurements(changed, start)[4:],
            ("+4.00000", "+4.00000", "+2.00000", "+1.00000"),
        )

    def test_shared_bias_interval_bound_distinguishes_order_and_conflicts(self):
        # (0, 2] and (2, 4] have no common point, and (1, 1] is empty.
        probes = [[[2, 0, 4, 2, 1, 1] + [0] * 6, [False] * 12, [9] * 12]]
        fit = report.separate_fit(probes)
        self.assertEqual(fit, (1, 3, 0))
        self.assertEqual(report.bounds(probes, 1, fit), (3, 0, 0, 1, 2, 1, 2, 2, 1, 1))
        self.assertEqual(report.bounds(probes, 1, tuple(reversed(fit)))[4], 1)
        all_scores = report.assignments(probes, fit)
        self.assertEqual(len(all_scores), 6)
        self.assertEqual(all_scores[0], 2)
        self.assertEqual(max(all_scores[1:]), 1)
        self.assertEqual(report.assignments(probes, (0, 0, 0)), [0] * 6)
        with self.assertRaises(ValueError):
            report.bounds(probes, 1, fit[:2])
        self.assertEqual(report.count([(0, 2), (2, 4)], 2), 1)
        self.assertEqual(report.count([(-1, 0), (0, 1)], 0), 1)
        self.assertEqual(report.optimum([(0, 0), (1, -1)]), (0, 0))
        with self.assertRaises(ValueError):
            report.optimum([(0, float("nan"))])

    def test_one_shift_limit_matches_complete_grid_with_ties(self):
        from itertools import product

        for bounds in product(range(-1, 2), repeat=6):
            points = list(zip(bounds[::2], bounds[1::2], strict=True))
            best = max(report.count(points, i / 2) for i in range(-3, 4))
            shift, score = report.optimum(points)
            self.assertEqual(best, score)
            self.assertEqual(report.count(points, shift), best)
