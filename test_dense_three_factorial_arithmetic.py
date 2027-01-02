import unittest
from unittest.mock import patch

import dense_three_factorial_arithmetic_report as report
import dense_three_factorial_measures as g
import dense_three_factorial_serve as v

f, c, r = g.f, g.c, g.r


class FourInputs(unittest.TestCase):
    def test_separation_and_edges(self):
        c.validate()
        self.assertEqual(len({key for s in c.ALL for key in c.requests(s)}), 1280)
        test = set(sum(c.families()[c.TEST[0]], ()))
        trained = set(sum(c.families()[c.TRAIN[0]], ()))
        self.assertFalse(test & trained)
        self.assertEqual(
            [len(x) for x in g.edges(c.N).values()], [512, 192, 320, 144, 48]
        )
        for form in c.ALL:
            self.assertEqual(
                {(cube[1][3] - cube[0][3]) // 2 for cube in c.families()[form]},
                {2, 4} if form in c.TRAIN else {1, 3},
            )
        with self.assertRaises(ValueError):
            c.validate_family(c.families()[c.TRAIN[0]][0][:-1])
        with self.assertRaises(ValueError):
            r.marker(r.CUBES, c.TRAIN[0])
        with self.assertRaises(ValueError):
            c.teacher(c.TRAIN[1])

    def test_all_or_no_correct(self):
        answers = {}
        for s in c.TEST:
            rows = c.panel(s)
            answers[s] = (c.q.score(rows, [(v.target, 1, True) for v in rows], []),)
        self.assertEqual(
            tuple(map(len, g.outcomes(answers, c.TEST, c.N))), (256, 512, 16)
        )
        answers[c.TEST[0]][0][c.q.MATH, 0, 0] = (True, False)
        self.assertEqual(
            tuple(map(len, g.outcomes(answers, c.TEST, c.N))), (255, 508, 15)
        )
        self.assertEqual(
            g.difference(set(), g.edges(4)[g.OTHER], 4), (0, 36, 0, 36, 36, 36)
        )

    def test_full_teacher_on_partial_pilot(self):
        teacher = {}
        for s in c.TEST:
            rows = c.panel(s)
            replies = [(v.target, 1, True) for v in rows]
            teacher[s] = c.q.score(rows, replies, []), replies
        lines = report.arithmetic({"120B": teacher, f.BASE: teacher}, c.TEST, 4)
        self.assertIn("| 120B | 0 | 64 | 128 | 36 | 12 | 80 | 4 |", lines)
        teacher[c.TEST[0]][1].clear()
        with self.assertRaises(ValueError):
            report.arithmetic({"120B": teacher}, c.TEST, 4)

    def test_main_effects_match_visible_change(self):
        import numpy as np

        cube = c.families()[c.TEST[0]][0]
        w = np.zeros((16, r.n.K))
        for i, point in enumerate(cube):
            w[i, 0] = c.surplus(point) + 0.5
            w[i, 1] = -w[i, 0]
        stats, roles = g.response(w)
        self.assertEqual(stats[1], 0)
        self.assertTrue(
            all(
                value > 0 and (rise, switch, hit) == (8, 3, 3)
                for value, rise, switch, hit in roles
            )
        )
        np.testing.assert_allclose(g.contrasts(w)[1], r.components(w)[0])
        interaction = np.array([v[0] * v[3] for v in c.SIGNS])
        w[:, 0] += 0.25 * interaction
        self.assertAlmostEqual(g.response(w)[0][1], 0.25)

    def test_nullspace_and_explicit_objective(self):
        import numpy as np

        rng = np.random.default_rng(177)
        guard = rng.normal(size=(4, 17))
        x = rng.normal(size=(32, 17))
        err = {k: rng.normal(size=32) for k in f.EDITS}
        deltas = f.solve(x, guard, err)
        for k, delta in deltas.items():
            np.testing.assert_allclose(guard @ delta, 0.0, atol=1e-10)
            signs = np.asarray(c.SIGNS)
            weight = np.eye(32)
            if k in (f.MAIN, f.ONE, f.SHAM):
                weight += 3 * np.kron(np.eye(2), signs @ signs.T / 16)
            matrix = np.block(
                [
                    [x.T @ weight @ x + f.f.f.ALPHA * np.eye(17), guard.T],
                    [guard, np.zeros((4, 4))],
                ]
            )
            solution = np.linalg.solve(
                matrix, np.r_[x.T @ weight @ err[k], np.zeros(4)]
            )
            np.testing.assert_allclose(solution[:17], delta, atol=1.0e-8)

    def test_target_effects_and_design(self):
        import numpy as np

        truth = f.targets(c.families()[c.TRAIN[0]])
        signs = np.asarray(c.SIGNS)
        self.assertFalse(np.array_equal(truth[f.MAIN], truth[f.SHAM]))
        np.testing.assert_allclose((truth[f.ONE] @ signs)[:, [0, 1, 3]], 0.0)
        np.testing.assert_array_equal(np.sign(truth[f.MAIN]), truth[f.BINARY])
        np.testing.assert_allclose(
            (truth[f.MAIN] @ signs)[:, 2], (truth[f.ONE] @ signs)[:, 2]
        )
        np.testing.assert_allclose(
            np.sort(truth[f.MAIN], axis=1), np.sort(truth[f.SHAM], axis=1)
        )

    def test_physical_split_and_dependencies(self):
        for device, total in [(v.CPU, 192), (v.GPU, 768)]:
            self.assertEqual(len(set(v.stage().inputs(device))), total)
            with (
                patch.object(r, "checked"),
                patch.object(v, "read", return_value={"digest": "ok"}),
                patch.object(v, "checksum"),
                patch.object(v.t.native, "built"),
                patch.object(v.a.t, "checked", return_value={v.a.z.EDGE: ({},)}),
            ):
                for i in range(len(v.ORDER) + 1):
                    cfg = v.config(device, i)
                    self.assertEqual(
                        (cfg["depth"], cfg["arm"]), v.stage().condition(device, i)
                    )
        jobs = list(v.jobs())
        self.assertEqual(len(jobs), 26)
        self.assertEqual(len({j.key for j in jobs}), 26)
        self.assertEqual(len({j.marker for j in jobs}), 26)
        self.assertEqual(jobs[-1].key, "portable-exit-factorial-teacher")
        self.assertEqual(jobs[-2].marker, v.marker(v.GPU, len(v.ORDER)))
