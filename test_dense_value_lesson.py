import unittest

import dense_value_lesson as capture
import dense_value_trial as trial
import dense_value_write as fit


class Trace(unittest.TestCase):
    def test_pair_reproduction_in_both_orders(self):
        yes, no = capture.base.cases.n.YES, capture.base.cases.n.NO
        first = [yes, 2, 1, no, 1, 4]
        second = [no, 1, 3, no, 2, 6]
        new = [first * 6 + second * 6] * capture.N
        previous = [first * 7 + second * 7 + [1e-8]] * capture.N
        results = capture.decode(new, previous)
        self.assertEqual(results[1]["full"][1], (no, -4))
        new[-1] = new[-1].copy()
        new[-1][49] = 1.3
        with self.assertRaises(ValueError):
            capture.decode(new, previous)

    def test_controls_and_orders(self):
        yes, no = capture.base.cases.n.YES, capture.base.cases.n.NO
        gold = [yes, no, yes, yes] * 96
        neutral = [(yes, 1)] * 384
        correct = [(i, 1 if i == yes else -1) for i in gold]
        first = {k: neutral for k in capture.MODES}
        first["full"] = correct
        self.assertEqual(capture.summary([first, first], gold)["full"][-1], "yes")
        for arm in ("center", "contrast", "swapped"):
            second = {**first, arm: correct}
            self.assertEqual(capture.summary([first, second], gold)["full"][-1], "no")
        changed = correct.copy()
        changed[2] = (no, -1)
        self.assertEqual(
            capture.summary([first, {**first, "full": changed}], gold)["full"][-1], "no"
        )

    def test_reduced_rank_penalty_and_alpha(self):
        import numpy as np

        rng = np.random.default_rng(8)
        x = rng.normal(size=(32, 6))
        y = x @ rng.normal(size=(6, 4))
        a, b, error = fit.regression(x, {"test": y})["test"]
        penalty = 0.01 * np.linalg.norm(x) ** 2 / len(x)
        expected = np.linalg.solve(x.T @ x + np.eye(6) * penalty, x.T @ y)
        self.assertTrue(np.allclose(2 * a.T.astype(float) @ b.T, expected, atol=0.002))
        self.assertTrue(0 < error < 0.01)
        with self.assertRaises(ValueError):
            fit.regression(x * 0, {"test": y})

    def test_targets_and_station_mismatch(self):
        import numpy as np

        y = np.arange(192 * 7).reshape(192, 7, 1)
        arms = fit.targets(y)
        wrong = arms[fit.SHAM][:, 0, 0] // 7
        self.assertEqual(sorted(wrong), list(range(192)))
        self.assertTrue((wrong // 16 != np.arange(192) // 16).all())
        self.assertTrue(np.array_equal(arms[fit.CENTER][:, 3:], y[:, 3:]))
        self.assertFalse(arms[fit.CENTER][:, :3].any())

    def test_position_guards_and_difference(self):
        import numpy as np

        data = np.zeros((2, capture.STRIDES[0]), dtype=np.float32)
        r = data[:, : -capture.H].reshape(2, 3, -1)
        r[:, :, 0] = [3, 2, 5]
        r[:, :, 1] = 6
        r[:, :, 1 + capture.H] = 2
        r[:, :, 1 + capture.H * 2] = -5
        data[:, -capture.H] = 100
        _, x, y = fit.unpack(data, [6, 6], False)
        self.assertEqual(x[0, :, 0].tolist(), [2, 2, 2, 4, 4, 4, 100])
        self.assertEqual(y[1, :, 0].tolist(), [-5, -5, -5, 0, 0, 0, 0])
        r[1, 0, 0] = 2
        with self.assertRaises(ValueError):
            fit.unpack(data, [6, 6], False)

    def test_dependency_and_acceptance(self):
        work = [*capture.jobs(), *fit.jobs(), *trial.jobs()]
        self.assertEqual(len({w.marker for w in work}), 16)
        self.assertEqual(fit.PARAMS, 409600)
        for k in capture.layout.FILES:
            restore = next(w for w in work if w.marker == trial.marker(k, trial.RESET))
            self.assertTrue(
                all(trial.marker(k, a) in restore.requires for a in fit.ARMS)
            )
        old = {"conflict": set(), "agreement": {1}}
        good = {**old, "conflict": set(range(384, 768, 32))}
        hits = {"initial": old, fit.FULL: good, fit.CENTER: old}
        self.assertTrue(trial.passes("initial", hits))
        self.assertFalse(trial.passes("initial", {**hits, fit.CENTER: good}))
        good["agreement"] = set()
        self.assertFalse(trial.passes("initial", hits))

    def test_factorial_energy_and_sign(self):
        import dense_value_modes as modes

        design = [modes.functions(q) for q in capture.base.cases.cases()]
        for j in range(0, len(design), 32):
            rows = design[j : j + 32]
            coeff, energy = modes.split([2 + 3 * y - 4 * z for _, y, z in rows], rows)
            self.assertEqual(coeff, [2, 3, -4])
            self.assertEqual(energy, [128, 144, 256, 0])
        with self.assertRaises(ValueError):
            modes.split([1] * 32, [design[0]] * 32)

    def test_transfer_needs_both_directions_and_unrelated_target(self):
        import dense_value_order as order

        shared = set(range(12))
        good = {"quartets": shared, "solved": set(range(48))}
        old = {"quartets": set(), "solved": {0, 2}}
        table = {order.JOINT: old, fit.FULL: good, fit.SHAM: old}
        self.assertTrue(order.passed(table))
        self.assertFalse(order.passed({**table, fit.SHAM: good}))
        self.assertFalse(
            order.passed(
                {
                    **table,
                    order.JOINT: {**old, "solved": {i for i in range(48) if i & 2}},
                }
            )
        )
        self.assertEqual(len({w.marker for w in order.jobs()}), 10)

    def test_scope_comparisons_and_recovery(self):
        import dense_value_scope as scope

        yes, no = capture.base.cases.n.YES, capture.base.cases.n.NO
        row = [yes, 3, 1, no, 0, 1]
        x = [row * 14] * 192
        reference = [row * 14 + [0.0]] * 192
        earlier = [row * 12] * 192
        scores = scope.decode(x, reference, earlier)
        self.assertEqual(scores[1]["donor"][0], (yes, 2))
        earlier[-1] = earlier[-1].copy()
        earlier[-1][61] = 1.25
        with self.assertRaises(ValueError):
            scope.decode(x, reference, earlier)
        gold = [yes, no, yes, yes] * 96
        neutral = [(yes, 1)] * 384
        correct = [(i, 1 if i == yes else -1) for i in gold]
        a = {k: neutral for k in scope.MODES}
        a.update(suffix=correct, donor=correct)
        self.assertEqual(scope.summary([a, a], gold)["suffix"][-1], "yes")
        self.assertEqual(
            scope.summary([a, {**a, "mixed": correct}], gold)["donor"][-1], "no"
        )

    def test_composition_keeps_product_and_reverses_once(self):
        import numpy as np

        import dense_value_product as prod

        original = {"blk.25.ffn_down.weight.lora_a": np.zeros((4, 8), np.float16)}
        product = {k: v + 1 for k, v in original.items()}
        edit = original.copy()
        for j in range(1, 26):
            edit[f"blk.{j}.attn_v.weight.lora_a"] = np.ones((4, 3072), np.float16)
            edit[f"blk.{j}.attn_v.weight.lora_b"] = np.ones((1024, 4), np.float16)
        for reverse in [True, False]:
            combined = prod.combine(product, original, edit, reverse)
            for k, v in combined.items():
                self.assertTrue(
                    (v == (-1 if reverse and k.endswith("_b") else 1)).all()
                )
        edit.update(product)
        with self.assertRaises(ValueError):
            prod.combine(product, original, edit)
        self.assertEqual(len({w.marker for w in prod.jobs()}), 10)

    def test_matched_month_in_both_orders(self):
        import dense_value_binding as m

        m.design()
        self.assertEqual(m.pairs(set(range(8)), False), {0, 1})
        self.assertEqual(m.pairs({1, 5, 2, 6, 3}, True), {2})
        self.assertEqual(len(m.pairs(set(range(384)), True)), 96)
