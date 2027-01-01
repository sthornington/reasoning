import unittest
from collections import Counter
from itertools import product

import numpy as np

import dense_three_mix_report as r
import dense_three_mix_variation as variation

exam, fit, study, test = r.exam, r.fit, r.study, r.test
mix = fit.inputs


class Factorial(unittest.TestCase):
    def test_histories(self):
        self.assertIs(mix.instrument().data.selected, mix.earlier.selected)
        self.assertIs(test.fresh.data.selected, mix.selected)
        seen = set()
        for module in (
            mix.prior,
            mix.earlier,
            mix.known,
            mix,
            mix.earlier.graphs,
            exam,
        ):
            prompts = {q.prompt for q in module.questions()}
            self.assertEqual(len(prompts), module.N)
            self.assertTrue(seen.isdisjoint(prompts))
            seen.update(prompts)
        for p in mix.PANELS:
            for q, a, b in zip(
                mix.questions()[mix.section(p)],
                mix.prior.questions(),
                mix.earlier.questions(),
                strict=True,
            ):
                src = a if p == mix.NEW_ASK else b
                self.assertEqual(
                    q.prompt.rsplit(". ", 2)[0], src.prompt.rsplit(". ", 2)[0]
                )
                self.assertNotEqual(q.prompt, src.prompt)
                self.assertEqual(a.answer, q.answer)
        self.assertEqual(
            Counter((k, v) for (k, _), v in exam.forms().items()),
            {(k, p): 4 for k, p in product(mix.prior.panel.FAMILIES, (0, 1))},
        )
        self.assertEqual(exam.reference().N, 3072)
        qs = exam.questions()
        left, right = (qs[exam.section(p)] for p in exam.PANELS)
        self.assertEqual(mix.prior.pairs(left), mix.prior.pairs(right))
        self.assertEqual([q.answer for q in left], [q.answer for q in right])

    def test_rotation(self):
        idx = mix.prior.pairs(mix.prior.questions())
        keys = sorted(idx, key=idx.get)
        p = fit.partners(keys)
        self.assertEqual(Counter(p), {1: 512, 2: 512, 3: 512})
        for k, i in idx.items():
            self.assertEqual({p[idx[*k[:-1], c]] for c in mix.prior.s.CODES}, {1, 2, 3})
            self.assertEqual(
                p[i], p[idx[k[0], k[1], 1 - k[2], 1 - k[3], 1 - k[4], 1 - k[5], k[6]]]
            )

    def test_solver(self):
        rng = np.random.default_rng(6011)
        z = rng.normal(size=(40, 12))
        delta = rng.normal(size=(40, 8))
        dual = fit.old.factors.source.solve(z @ z.T, delta, fit.solver.RIDGE)
        np.testing.assert_allclose(fit.ridge(z, delta), z.T @ dual, atol=1e-9)
        keys = list(
            product(
                ["demo"], range(2), *(range(2) for _ in range(4)), mix.prior.s.CODES
            )
        )
        x = rng.normal(size=(4, len(keys), 12))
        h = rng.normal(size=(4, len(keys), 8))
        guard = rng.normal(size=(2, 12))
        w = rng.normal(size=(12, 8))
        models = fit.learn(x, h, guard, w, keys)
        for m in models.values():
            np.testing.assert_allclose(guard @ (m - w), 0, atol=1e-5)
        np.testing.assert_allclose(
            np.linalg.norm(models[fit.FULL] - w),
            np.linalg.norm(models[fit.SHUFFLE] - w),
            rtol=1e-5,
        )
        x[2:] *= -1
        changed = fit.learn(x, h, guard, w, keys)
        np.testing.assert_array_equal(changed[fit.JOINT], models[fit.JOINT])
        self.assertFalse(np.array_equal(changed[fit.ROTATE], models[fit.ROTATE]))
        with self.assertRaises(ValueError):
            fit.learn(x[:3], h, guard, w, keys)

    def test_interaction(self):
        rng = np.random.default_rng(31815)
        x, h = rng.normal(size=(64, 12)), rng.normal(size=(64, 8))
        s, j = rng.normal(size=(2, 12, 8))
        m = {
            study.SHARED: s,
            fit.JOINT: j,
            study.GATE: np.column_stack((j[:, :4], s[:, 4:])),
            study.VALUE: np.column_stack((s[:, :4], j[:, 4:])),
        }
        signals, err = study.interaction(h, m, x)
        self.assertLess(err, 1e-9)
        self.assertFalse(np.allclose(signals[study.SUM], signals[fit.JOINT]))
        m[study.GATE][0, 1] += 1
        with self.assertRaises(ValueError):
            study.interaction(h, m, x)
        parts = {k: [{k, 0} for _ in study.SIZES] for k in study.GROUPS["every"]}
        for name in study.GROUPS:
            self.assertEqual(study.combine(parts)[name], [1] * 5)

    def test_scenario_changes(self):
        first = {(i, 0) for i in range(8)}
        new = {(i, 1) for i in range(8)}
        self.assertEqual(variation.contrast(first, first | new), (8, 0, 8, 0, 8, 8, 8))
        self.assertEqual(variation.contrast(first, new), (8, 8, 0, 0, 0, 0, 0))
        gains, losses, plus, minus, net, low, high = variation.contrast(
            first, {(0, i) for i in range(9)}
        )
        self.assertEqual((gains, losses, plus, minus, net), (8, 7, 1, 7, 1))
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        with self.assertRaises(ValueError):
            variation.contrast(first, {(8, 1)})

    def test_generation(self):
        jobs = [
            *mix.jobs(),
            *fit.jobs(),
            *study.jobs(),
            *exam.jobs(),
            *test.jobs(),
            *test.transfer(test.trial.TOOLS),
            *test.transfer(test.trial.REPLAY),
        ]
        self.assertEqual(len(jobs), 67)
        self.assertEqual(len({j.key for j in jobs}), 67)
        self.assertEqual(len({j.marker for j in jobs}), 67)
        markers = {j.marker for j in jobs}
        self.assertTrue(
            set(r.milestones()) <= markers | {j.marker for j in r.paired.test.pairs()}
        )
        for c in fit.CUTS:
            for p in exam.PANELS:
                stage = test.fresh.stage(p, c)
                for a in fit.ORDER[:-1]:
                    self.assertEqual(stage.fit.head(a), fit.head(c, a))
                # Fresh runs start from the wider student, before the first cut.
                self.assertEqual(
                    stage.fit.head(fit.RESET), stage.fit.head(test.trial.BASE)
                )
                self.assertNotEqual(stage.fit.head(fit.RESET), stage.fit.head(fit.BASE))
            for p in (test.trial.TOOLS, test.trial.REPLAY):
                for j in test.transfer(p):
                    if j.command[-2] == c:
                        self.assertIn(
                            test.fresh.marker(exam.NEW, c, fit.RESET), j.requires
                        )
                        self.assertIn(fit.marker(c), j.requires)
            self.assertEqual(fit.head(c, fit.JOINT), fit.old.head(c, fit.JOINT))


if __name__ == "__main__":
    unittest.main()
