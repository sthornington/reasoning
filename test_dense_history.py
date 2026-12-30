from unittest import TestCase

import dense_history_fit as f
import dense_history_report as report
import dense_history_trial as t
import dense_history_year as hy
import dense_offset_report as offset
import dense_offset_year as year


class HistoryFit(TestCase):
    def test_joint_constraints_and_controls(self):
        import torch

        rng = torch.Generator().manual_seed(179)
        x = torch.randn(4, 12, 96, generator=rng).double()
        y = torch.randn(4, 12, 36, generator=rng).double()
        anchors = torch.randn(9, 96, generator=rng)
        params, delta, stats = f.solve(x, y, anchors)
        self.assertLess(stats["error"], 1e-9)
        self.assertLess(stats["leak"], 1e-9)
        self.assertEqual(stats["protected"], 46)
        self.assertEqual(set(params), set(f.ARMS))
        a, b = (u.double() for u in params[f.REMOVE])
        actual = 2 * b @ a
        self.assertAlmostEqual(float(f.norm(a, b) * 2), float(actual.norm()), places=7)
        self.assertTrue(torch.allclose(f.means(x) @ actual.T, -delta, atol=0.002))
        self.assertLess(float((x[:, 6:] @ actual.T).abs().max()), 0.005)
        self.assertLess(float((anchors.double() @ actual.T).abs().max()), 0.005)
        self.assertLess(
            float(((x[:, :6:2] - x[:, 1:6:2]) @ actual.T).abs().max()), 0.005
        )
        self.assertTrue(torch.equal(params[f.REMOVE][1], -params[f.ADD][1]))
        self.assertFalse(torch.equal(params[f.REMOVE][1], params[f.CYCLE][1]))

    def test_protected_history_and_different_widths(self):
        import torch

        x = torch.ones(3, 12, 60)
        with self.assertRaises(ValueError):
            f.solve(x, x, x[0])
        with self.assertRaises(ValueError):
            f.solve(x, x, x[0, :, :5])
        with self.assertRaises(ValueError):
            f.means(x[:, :6])

    def test_lesson_slots_and_cost(self):
        self.assertEqual(f.PARAMS, 17920)
        for k in f.f.CUTS:
            self.assertIn(f.cut.marker(k), f.job(k).requires)
            self.assertEqual(f.job(k).marker, f.marker(k))
        with self.assertRaises(ValueError):
            f.path(f.m.C, f.INDEX)


class Reporting(TestCase):
    def test_conservation_requires_all_controls_and_no_losses(self):
        def results(pairs, search, read):
            return {
                word + " " + task: set(hits)
                for word in ("Both", "Familiar", "Reworded")
                for task, hits in (
                    ("Search", search),
                    ("Read", read),
                    ("Paired search", pairs),
                )
            }

        teacher = results([1, 2, 3], [1], [2])
        models = {
            hy.START: results([1], [1], [2, 7]),
            hy.CHOSEN: results([1, 2], [1], [2]),
            hy.WEAK: results([1, 4], [], []),
            hy.CYCLE: results([3], [], []),
        }

        def counts():
            return offset.conservation(models, teacher, hy.CHOSEN, (hy.WEAK, hy.CYCLE))

        self.assertEqual(counts(), (2, 1, 1, 1, 0, 0, True))
        models[hy.CYCLE] = results([2, 3], [], [])
        self.assertFalse(counts()[-1])
        models[hy.CYCLE] = results([], [], [])
        models[hy.CHOSEN] = results([1, 2], [], [2])
        self.assertEqual(counts()[-3:], (1, 0, False))

    def test_spread_and_paired_commands(self):
        probes = [
            ([0, 0, -2, 0, -3, -1], [True] * 6 + [False, True] * 3, None),
            ([5] * 6, [False] * 2 + [True] * 10, None),
        ]
        rms, complete = report.spread(probes)
        self.assertAlmostEqual(rms, (1 / 3) ** 0.5)
        self.assertEqual(complete, 1)
        self.assertEqual(len(report.solved(probes, 0)), 5)
        self.assertEqual(report.solved(probes, 6), {(1, 6), (1, 8), (1, 10)})

    def test_pair_transitions(self):
        keys = [(f"Search {label}", i) for i, label in enumerate("BAABB")]
        before = dict(zip(keys, ["no", "both", "yes", "both", "one"], strict=True))
        after = dict.fromkeys(keys, "both")
        after[keys[1]] = "no"
        self.assertEqual(offset.changes(before, after), (1, 1, 3, 1, 2, 1, 1))
        swap = dict(before)
        swap[keys[0]] = "both"
        self.assertEqual(report.origins(before, after, swap), (3, 1, 1, 0, 1, 0, 1))
        with self.assertRaises(ValueError):
            report.origins(before, after, {})
        with self.assertRaises(ValueError):
            offset.changes(before, {})

    def test_both_wordings_must_solve_the_same_pair(self):
        scores = {
            "Both Search": {1},
            "Familiar Search": {1, 2},
            "Reworded Search": {1, 3},
        }
        self.assertEqual(offset.common(scores, "Search"), {1})
        scores["Both Search"] = {2}
        with self.assertRaises(ValueError):
            offset.common(scores, "Search")


class Deployment(TestCase):
    def test_history_year_reuses_the_same_start(self):
        jobs = list(hy.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 8)
        for j in jobs:
            k, a = j.command[-2:]
            self.assertEqual(hy.marker(k, a), j.marker)
            self.assertEqual(hy.marker(k, hy.START), year.marker(k, year.START))
            self.assertIn(year.marker(k, year.cut.CHOSEN), j.requires)
            self.assertIn(t.marker(k, a, t.v.TOOLS), j.requires)
            self.assertIn(hy.marker(k, hy.ORDER[hy.ORDER.index(a) - 1]), j.requires)
            self.assertEqual(len(j.requires), len(set(j.requires)))

    def test_history_dependency_chain(self):
        done = set()
        for mode in (t.v.TOOLS, t.v.THINK):
            for job in t.jobs(mode):
                driver, k, a, m = job.command[-4:]
                self.assertEqual((driver, m), ("dense_history_trial.py", mode))
                self.assertEqual(t.marker(k, a, m), job.marker)
                self.assertIn(f.marker(k), job.requires)
                self.assertIn(t.t.marker(k, t.original(k), m), job.requires)
                self.assertEqual(t.original(k), t.e.OWN if k == f.m.C else t.e.MOVED)
                if m == t.v.THINK:
                    self.assertIn(t.marker(k, t.RESET, t.v.TOOLS), job.requires)
                if a != t.ORDER[0]:
                    self.assertIn(
                        t.marker(k, t.ORDER[t.ORDER.index(a) - 1], m), job.requires
                    )
                done.add(job.marker)
        self.assertEqual(len(done), 16)

    def test_other_year_sources(self):
        jobs = list(year.jobs())
        self.assertEqual(len(jobs), 10)
        for job in jobs:
            k, a = job.command[-2:]
            self.assertEqual(job.marker, year.marker(k, a))
            file, marker = year.source(k, a)
            self.assertIn(marker, job.requires)
            self.assertIn(year.y.season.marker("teacher"), job.requires)
            if a in (year.START, year.RESET):
                self.assertEqual(file, t.e.path(k, t.original(k)))
            else:
                self.assertEqual(file, year.cut.path(k, a))
            if a != year.START:
                prev = year.ORDER[year.ORDER.index(a) - 1]
                self.assertIn(year.marker(k, prev), job.requires)

    def test_history_adapter_config_for_both_modes(self):
        from unittest.mock import patch

        def base(name, mode, inputs):
            val = {"model": "base"}
            if mode == t.v.TOOLS:
                val["adapter"] = None
            return val

        with (
            patch.object(t.t, "config", base),
            patch.object(
                f, "records", return_value={"files": {a: {"sha": a} for a in f.ARMS}}
            ),
            patch.object(t, "checksum", return_value="hash"),
            patch.object(t, "read", return_value={"digest": "ok"}),
        ):
            for a in t.ORDER:
                name = t.key(f.m.L, a)
                tool = t.config(name, t.v.TOOLS)
                reason = t.config(name, t.v.THINK)
                self.assertEqual(tool["adapter"], reason.get("adapter"))
                self.assertEqual("adapter" in reason, a != t.RESET)
                self.assertEqual(tool["adapter"], None if a == t.RESET else a)
