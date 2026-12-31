"""Validate the knockout calculation, channel slices, and paired evaluation schedule."""

from unittest import TestCase

import dense_scale_memory_report as report

trial, study, d = report.trial, report.study, report.d


class MemoryTest(TestCase):
    def test_deletions(self):
        import numpy as np

        rng = np.random.default_rng(4235)
        parent = rng.normal(size=(study.z.N * study.z.STEPS, 9)).astype("f")
        weights = [rng.normal(size=(6, 9)).astype("f") for _ in range(2)]
        gain = rng.normal(size=9).astype("f")
        perm = rng.permutation(9)
        branches = rng.normal(size=(3, *parent.shape)).astype("f")
        branches[0] = 0
        result, err = study.effects(parent, branches, gain, weights, 1e-6, perm)
        self.assertLess(err, 1e-6)
        self.assertTrue(all(abs(v[0]) < 1e-12 for v in result.values()))

        def normalize(v):
            return v * gain / np.sqrt(np.square(v).mean(axis=-1, keepdims=True) + 1e-6)

        for label, w in zip(("key", "value"), weights, strict=True):
            for prefix, cols in (("", np.arange(9)), ("other-", perm)):
                source = normalize(parent) @ w[:, cols].T
                revised = normalize(parent - branches[1]) @ w[:, cols].T

                def pairs(v):
                    q = v.reshape(2, 24, 2, 6, -1)
                    return [q, q[:, :, 0, 2:] - q[:, :, 1, 2:]]

                ratios = []
                for x, y in zip(pairs(source), pairs(revised), strict=True):
                    dims = tuple(i for i in range(x.ndim) if i not in (0, x.ndim - 2))
                    ratios.append(
                        np.mean(
                            np.square(x - y).sum(axis=dims)
                            / np.square(x).sum(axis=dims)
                        )
                    )
                self.assertAlmostEqual(
                    result[prefix + label][1], float(np.mean(ratios)), places=5
                )
        self.assertRaises(ValueError, study.score, parent[:4], branches)
        self.assertRaises(ValueError, study.score, parent * 0, branches)

    def test_rank_and_physical_width(self):
        scores = {name: list(range(33)) for name in study.RANKS}
        scores["scrambled"].reverse()
        masks = study.selected(scores)
        self.assertEqual(masks["memory7"], list(range(7, 33)))
        self.assertEqual(masks["scrambled14"], list(range(19)))
        for name in study.RANKS:
            self.assertLess(set(masks[name + "14"]), set(masks[name + "7"]))
        parent = 2975422208
        self.assertEqual(parent - d.budget(14)[0], 2278835968)
        self.assertEqual(d.budget(14)[0], 2 * d.budget(7)[0])
        for m in study.ARMS:
            pack = d.writer(m)
            self.assertEqual(pack.WIDTHS[:23], [256 * len(masks[m])] * 23)
            self.assertEqual(pack.WIDTHS[23:], [8448] * 3)
            self.assertEqual(pack.files("cut"), d.files(m))
        self.assertEqual(d.f.KEEP, 19)
        scores["memory"][5] = float("nan")
        self.assertRaises(ValueError, study.selected, scores)

    def test_controls(self):
        tasks = list(trial.prepare())
        for mode in trial.MODES:
            stream = list(trial.jobs(mode))
            self.assertEqual(len(stream), 7)
            self.assertTrue(all(x.marker in stream[-1].requires for x in stream[:-1]))
            for task in stream:
                self.assertIn(d.READY, task.requires)
                self.assertIn(study.TEST, task.requires)
                self.assertEqual(task.command[-3], trial.SCRIPT.name)
            tasks += stream
        self.assertEqual(len(tasks), len({x.key for x in tasks}))
        self.assertEqual(len(tasks), len({x.marker for x in tasks}))
        contrasts = list(report.contrasts(set(study.ARMS) | {"padded", "fit"}))
        self.assertEqual(len(contrasts), 21)
        self.assertEqual(len(set(contrasts)), 21)
        self.assertIn(("residual7", "memory7"), contrasts)
        self.assertIn(("scrambled14", "memory14"), contrasts)
        self.assertIn(("memory7", "memory14"), contrasts)

    def test_replication(self):
        m = report.repeat
        first = list(m.jobs(m.t.DIRECT))
        long = list(m.jobs(m.t.LONG))
        self.assertEqual(len(first), 8)
        self.assertEqual(first[0].command[-1], m.CUT)
        self.assertIn(first[-1].marker, long[0].requires)
        self.assertTrue(all(a.marker in long[-1].requires for a in long[:-1]))
        self.assertEqual(
            m.stage().marker(m.c.BASE), m.other.study().student().marker(m.c.BASE)
        )
        self.assertNotEqual(first[-1].marker, m.trial.sealed().marker(m.c.RESET))
        goal = None, {"answer": {1, 2, 3}, "reversal": {1, 2}}
        base = None, {"answer": {1}, "reversal": {1}}
        trials = {k: goal for k in ("residual14", "scrambled14")}
        trials["fit"] = trials[m.CUT] = base
        self.assertTrue(m.passed(trials, goal))
        trials[m.CUT] = None, {"answer": set(), "reversal": {1, 2}}
        self.assertFalse(m.passed(trials, goal))
        trials[m.CUT] = None, {"answer": {1, 2, 3}, "reversal": set()}
        self.assertFalse(m.passed(trials, goal))

    def test_broad(self):
        m = report.broad
        jobs = list(m.jobs())
        self.assertEqual(set(m.ORDER), set(d.ARMS))
        self.assertEqual(len(jobs), len(d.ARMS))
        self.assertEqual(next(m.entry.jobs()).marker, m.marker("fit"))
        tool = trial.experiment().panel(trial.TOOLS)
        for task, name in zip(jobs, m.ORDER, strict=True):
            self.assertEqual(task.marker, m.marker(name))
            self.assertEqual(task.command[-2:], (m.SCRIPT.name, name))
            self.assertIn(m.marker("padded"), task.requires)
            self.assertIn(m.marker("fit"), task.requires)
            self.assertIn(tool.marker(trial.c.RESET, trial.TOOLS), task.requires)
            self.assertIn(tool.marker(name, trial.TOOLS), task.requires)
