import unittest

import dense_date_policy as policy
import dense_evidence_interaction as e
import dense_month_transfer as t


class TestInteraction(unittest.TestCase):
    def test_interaction_removes_common_digit_effect(self):
        import numpy as np

        data = np.array([[1, 7, 5, 11], [3, 4, 8, 11]])
        self.assertEqual(e.interaction(data).tolist(), [0, 2])

    def test_signed_extremes_and_disjoint_control(self):
        import numpy as np

        x = np.zeros((24, 4, 112))
        x[:, 3, :] = np.arange(-56, 56)
        a = e.select(x)
        self.assertEqual(a[e.PLUS][0], 111)
        self.assertEqual(a[e.MINUS][0], 0)
        self.assertEqual(len({i for v in a.values() for i in v}), 96)
        with self.assertRaises(ValueError):
            e.select(x[:23])

    def test_clamp_preserves_card_means(self):
        import numpy as np

        x = np.arange(16).reshape(1, 4, 4).astype(float)
        y = e.patch(x, x, np.eye(4), [1], True)
        self.assertEqual(y[0, :, 1].tolist(), [3, 3, 11, 11])
        self.assertTrue(np.array_equal(y[:, :, 0], x[:, :, 0]))
        self.assertFalse(np.any(e.patch(x, x, np.eye(4), [1], False)[:, :, 1]))

    def test_output_contrast_preserves_verdict_difference(self):
        import numpy as np

        h = np.random.default_rng(106).normal(size=(4, 96))
        shift = (h @ t.dual(h)).T
        self.assertTrue(np.allclose(t.contrasts(shift), np.eye(2)))
        self.assertTrue(np.allclose(shift[:, 0], shift[:, 1]))
        self.assertTrue(np.allclose(shift.sum(1), 0))

    def test_targets_only_intervene_on_crossed_rows(self):
        import numpy as np

        rng = np.random.default_rng(292)
        z = rng.normal(size=(384, 8))
        x = rng.normal(size=(384, 9))
        w = rng.normal(size=(9, 8))
        head = rng.normal(size=(4, 9))
        goals = t.targets(z, x, w, head, 1e-5, {e.MINUS: [0], e.MATCH: [1]})
        active = np.array([j % 8 < 4 and bool(j & 16) for j in range(384)])
        for arm in t.ARMS:
            self.assertTrue(
                np.array_equal(goals[arm][~active], goals[t.ORDINARY][~active])
            )
        self.assertTrue(
            np.array_equal(
                goals[t.SWAP][active], goals[t.CLAMP][np.where(active)[0] ^ 1]
            )
        )
        with self.assertRaises(ValueError):
            t.targets(z[:90], x, w, head, 1e-5, {})

    def test_edit_preserves_unrelated_factors(self):
        import numpy as np

        a, b = t.fit.prior.A, t.fit.prior.B
        m = {a: np.zeros((32, 8)), b: np.zeros((11, 32)), "other": np.arange(8)}
        m[a][:30] = 1
        out = t.combine(m, np.ones((2, 8)), np.ones((11, 2)))
        self.assertTrue(np.array_equal(m[a][:30], out[a][:30]))
        self.assertFalse(np.any(m[a][t.SLOTS]))
        self.assertIs(out["other"], m["other"])
        with self.assertRaises(ValueError):
            t.combine(out, np.ones((2, 8)), np.ones((11, 2)))

    def test_guards_cannot_be_offset_by_net_gains(self):
        scores = {
            arm: {True: {"four": 1, "delta": 1, "hits": {1}}, False: {"hits": {1}}}
            for arm in policy.ORDER
        }
        scores[t.CLAMP][True] = {"four": 2, "delta": 2, "hits": {1, 2}}
        self.assertTrue(policy.passes(scores))
        scores[t.CLAMP][False]["hits"] = {2, 3}
        self.assertFalse(policy.passes(scores))

    def test_rollback_is_last(self):
        jobs = {j.marker: j for j in policy.jobs()}
        self.assertEqual(len(jobs), 17)
        for k in t.FILES:
            for a in t.ARMS:
                self.assertIn(
                    policy.marker(k, a), jobs[policy.marker(k, policy.RESET)].requires
                )
