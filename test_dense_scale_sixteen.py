"""Check real Q3_K layout, independent decoding, selection and queue dependencies."""

import json
from unittest import TestCase

import dense_scale_sixteen_trial as trial
from skills_probe import digest

d = trial.d
u, f = d.u, d.f


class TestSixteen(TestCase):
    def test_roundtrip(self):
        import numpy as np

        import bit_tensors

        gg = bit_tensors.library()
        rng = np.random.default_rng(244)
        raw = rng.integers(0, 256, (5, 4, 110), dtype="u1")
        scales = rng.uniform(-0.015, 0.015, (5, 4)).astype("<f2")
        scales[1, :] = 0
        raw[:, :, 108:] = scales.view("u1").reshape(5, 4, 2)
        parts = u.decode(raw)
        self.assertTrue(np.array_equal(raw, u.encode(*parts)))
        q, s, m = u.reblock(parts, list(range(64)))
        self.assertTrue(np.array_equal(raw, u.encode(q, s, m)))
        reordered = [*range(32, 48), *range(16)]
        self.assertTrue(
            np.array_equal(u.encode(*u.reblock(parts, reordered)), raw[:, [2, 0]])
        )
        pick = rng.permutation(64).tolist()[:32]
        q, s, m = u.reblock(parts, pick)
        np.testing.assert_array_equal(q, parts[0][:, pick])
        new = u.encode(q, s, m)
        for v, w in zip(u.decode(new), (q, s, m), strict=True):
            np.testing.assert_array_equal(v, w)
        actual = gg.dequantize(new.reshape(5, -1), gg.GGMLQuantizationType.Q3_K)
        expected = (
            (q.astype("f") - 4) * (s * m.astype("f").repeat(16, axis=1))[:, :, None]
        ).reshape(5, -1)
        np.testing.assert_array_equal(actual, expected)
        old = gg.dequantize(raw.reshape(5, -1), gg.GGMLQuantizationType.Q3_K)
        bound = (0.52 * np.abs(m.astype("f")) + 1e-6).repeat(256, axis=1) * 4
        self.assertTrue((np.abs(actual - old[:, u.columns(pick)]) <= bound).all())
        self.assertRaises(ValueError, u.reblock, parts, pick[:-1])
        self.assertRaises(ValueError, u.reblock, parts, [0] * 32)
        self.assertRaises(ValueError, u.reblock, parts, [127] + pick[1:])
        q[:] = 8
        self.assertRaises(ValueError, u.encode, q, s, m)

    def test_gram_and_swaps(self):
        import numpy as np

        rng = np.random.default_rng(312)
        for n in (16, 28, 33):
            mat = rng.normal(size=(n, 12))
            gram = mat @ mat.T
            chosen = u.selection(gram, 9)
            self.assertEqual(chosen, f.select(gram, 9))
            layouts, count = u.masks(gram, 5, 9)
            self.assertEqual(chosen[1], count)
            self.assertEqual(chosen[0], layouts[u.SOURCE])
            self.assertEqual(sorted(layouts[u.SORTED]), sorted(layouts[u.SHUFFLE]))
            self.assertEqual(
                layouts[u.DIAGONAL], np.argsort(-np.diag(gram)).tolist()[:9]
            )
            self.assertEqual((layouts, count), u.masks(gram, 5, 9))
        self.assertRaises(ValueError, u.selection, np.eye(10), 10)

    def test_movement_and_serialization(self):
        import numpy as np

        rng = np.random.default_rng(892)
        x = rng.normal(size=(5, 12)).astype("f")
        y = d.fit.scores(x, x + 1, [(np.arange(5), None)] * 4)
        self.assertEqual(digest(y), digest(json.loads(json.dumps(y))))
        pick = rng.permutation(528).tolist()[:304]
        weights = {
            f"blk.{k}.ffn_down.weight" + f.a.A: rng.normal(size=(4, d.d.HIDDEN)).astype(
                "<f2"
            )
            for k in range(14)
        }
        out = d.restrict(weights, [{"keep": pick}] * 23)
        for key, arr in out.items():
            np.testing.assert_array_equal(arr, weights[key][:, u.columns(pick)])
        self.assertEqual(f.BLOCK, 256)

    def test_scheduling(self):
        tasks = list(trial.prepare())
        for mode in trial.MODES:
            suite = list(trial.jobs(mode))
            self.assertIn(d.READY, suite[0].requires)
            self.assertIn(d.fit.HELD, suite[0].requires)
            self.assertIn(trial.SCRIPT.name, suite[0].command)
            self.assertTrue(all(x.marker in suite[-1].requires for x in suite[:-1]))
            tasks.extend(suite)
        self.assertEqual(len(tasks), 28)
        self.assertEqual(len({x.key for x in tasks}), 28)
        self.assertEqual(len({x.marker for x in tasks}), 28)
        tool = next(trial.jobs(trial.TOOLS))
        for mode in (trial.FIRST, trial.SECOND):
            self.assertIn(list(trial.jobs(mode))[-1].marker, tool.requires)
        self.assertIn(
            list(trial.jobs(trial.TAG))[-1].marker,
            next(trial.jobs(trial.t.LONG)).requires,
        )

    def test_order_controls(self):
        import dense_scale_sixteen_order_trial as other

        self.assertFalse(set(other.d.ARMS) & set(d.ARMS))
        self.assertNotEqual(other.d.ROOT, d.ROOT)
        self.assertEqual(trial.controller.d.ARMS, u.ARMS)
        self.assertEqual(other.driver.controller.d.ARMS, other.d.ARMS)
        wrapper = other.order.at(other.d.READY, lambda p, verify=False: (p, verify))
        self.assertEqual(wrapper(), (other.d.READY, False))
        self.assertEqual(wrapper(d.READY, True), (d.READY, True))
        self.assertEqual(wrapper(verify=True), (other.d.READY, True))
        for mode in trial.MODES:
            group = list(other.jobs(mode))
            primary = list(trial.jobs(mode))
            self.assertTrue(all(primary[-1].marker in task.requires for task in group))
            self.assertFalse({x.marker for x in group} & {x.marker for x in primary})
            self.assertTrue(all(x.marker in group[-1].requires for x in group[:-1]))
            self.assertIn(other.d.READY, group[0].requires)
            self.assertTrue(all(x.command[-3] == other.SCRIPT.name for x in group))
            self.assertTrue(all(x.command[-3] == trial.SCRIPT.name for x in primary))

    def test_summary(self):
        import dense_scale_sixteen_report as report

        layouts = report.LAYOUTS
        self.assertEqual(set(layouts), set(d.ARMS) | set(report.extra.d.ARMS))
        pairs = list(report.contrasts(layouts))
        self.assertEqual(len(pairs), 15)
        self.assertEqual(len(set(pairs)), 15)
        for a, b in pairs:
            if a != "fit":
                self.assertEqual(
                    sum(x == y for x, y in zip(layouts[a], layouts[b], strict=True)), 1
                )
        stats = report.summary(
            [[2, 3, 4, 5], [4, 1, 3, 6]], [[3, 2, 4, 6], [5, 0, 4, 0]]
        )
        self.assertEqual(stats[-4:], [2, 0, 1, 1])
        self.assertEqual(stats[4], "3.500000")
        self.assertRaises(ValueError, report.summary, [[2, 3]], [[2, 3]])

    def test_opening(self):
        from types import SimpleNamespace

        import dense_scale_sixteen_opening as op

        z = op.stage()
        p = op.prior.stage()
        self.assertNotEqual(z.ROOT, p.ROOT)
        self.assertEqual(z.REPEATS, p.REPEATS)
        self.assertEqual(z.TOTAL, 3 * op.t.N)
        self.assertEqual(z.SPLITS, ("held",))
        self.assertEqual(z.reader().SIZE, z.TOTAL)
        tasks = list(op.jobs())
        self.assertEqual(len(tasks), 8)
        self.assertTrue(all(x.marker in tasks[-1].requires for x in tasks[:-1]))
        for code, (a, b) in op.t.s.CODES.items():
            q = SimpleNamespace(code=code)
            logits = [0.0] * 10
            self.assertEqual(op.decode(q, logits, False), "")
            for i, option in enumerate((a, b), 1):
                logits[op.c.trace.x.TARGETS.index(op.prior.TOKENS[option])] = i
                self.assertEqual(op.decode(q, logits, False), option)

    def test_grouped_changes(self):
        import dense_scale_sixteen_report as report

        goal = {(0, 1), (0, 2), (1, 1), (2, 1), (2, 2)}
        before = {(0, 1), (0, 2), (2, 1)}
        after = {(1, 1), (2, 2), (1, 3)}
        self.assertEqual(
            report.grouped(range(4), before, after, goal), (4, 1, 1, 2, -1, -2, 1)
        )
