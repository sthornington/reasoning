from unittest import TestCase

import rule_local_repair as r

m = r.m


class Local(TestCase):
    def test_archive_losses_track_same_topic_and_exact_database_key(self):
        import rule_local_switch as s

        def item(condition, first, solved, repeated):
            q = {
                "uid": condition,
                "condition": condition,
                "observation": condition,
                "need": "web",
            }
            return (q, first, solved, repeated)

        a = {
            "card": item("card", True, True, False),
            "mismatch": item("mismatch", False, False, True),
            "wrong": ({}, True),
        }
        b = {
            "card": item("card", False, False, True),
            "mismatch": item("mismatch", True, False, False),
            "wrong": ({}, False),
        }
        self.assertEqual(s.redundant({0: a, 1: b}), [1, 1, 1, 1, 1, 1, 1, 1])
        a["mismatch"] = item("mismatch", False, False, False)
        self.assertEqual(s.redundant({0: a, 1: b}), [1, 1, 1, 0, 0, 1, 0, 0])
        a["mismatch"][0]["need"] = "both"
        self.assertRaises(ValueError, s.redundant, {0: a, 1: b})

    def test_tool_contrast_can_improve_without_correct_output(self):
        import torch

        import rule_local_fidelity as f

        z = torch.tensor(
            [[1.0, 0.0, 3.0], [0.0, 1.0, 4.0], [4.0, 0.0, 2.0], [1.0, 5.0, 3.0]]
        )
        targets = torch.tensor([0, 1, 0, 1])
        margin = z[:, 0] - z[:, 1]
        data = f.metrics(z, targets, margin)
        self.assertEqual(data[0], [1.0, -2.0, 0.0])
        self.assertEqual(data[1], [-1.0, -3.0, 0.0])
        self.assertEqual(f.summary(data), [1, 1, 1, "+0.000", "-0.500"])
        self.assertIn(r.DONE, f.job().requires)

    def test_card_switch_must_follow_the_same_decision_under_both_wordings(self):
        import rule_local_switch as s

        def panel(wording):
            return {
                key: {
                    name: ({"q": wording, "topic": key}, True, True)
                    for name in s.CONDITIONS
                }
                for key in range(3)
            }

        first, second = panel("first"), panel("second")
        for part, key, name in ((first, 0, "card"), (second, 1, "wrong")):
            part[key][name] = (part[key][name][0], False, False)
        second[2]["card"] = (second[2]["card"][0], True, False)
        self.assertEqual(s.joint([first, second]), [2, 2, 1, 1, 2, 0])
        second[0]["mismatch"][0]["topic"] = 5
        self.assertRaises(ValueError, s.joint, [first, second])
        second.pop(0)
        self.assertRaises(ValueError, s.joint, [first, second])

    def test_swaps_cancel_uniform_push_and_require_both_directions(self):
        self.assertEqual(m.contrast([[9, 7], [5, 7], [5, 4], [8, 9]]), [2, 1])
        self.assertEqual(m.contrast([[2, 1], [2, 1]]), [0])
        self.assertRaises(ValueError, m.contrast, [[5, 3]])

    def test_cost_and_control_use_same_sites(self):
        widths = [256 * w for w in [15] * 8 + [24] * 10 + [33] * 8]
        groups = m.site_groups(widths)
        score = {i: i for i in range(18)}
        high, even, low = (r.layout(groups, score, name) for name in r.ARMS)
        for i in range(18):
            self.assertEqual(high[i] + low[i], 2 * even[i])
        self.assertEqual(high[7], 64)
        self.assertEqual(high[8], 16)
        self.assertEqual(
            len(
                {
                    sum(level * (widths[i] + 3072) for i, level in ranks.items())
                    for ranks in (high, even, low)
                }
            ),
            1,
        )
        self.assertRaises(ValueError, m.site_groups, widths[:-1])

    def test_ridge_matches_direct_whitened_solution(self):
        import torch

        torch.manual_seed(191)
        x = torch.randn(17, 10)
        y = torch.randn(17, 7)
        factors = m.solve(x, y, [1, 4, 7])
        z = x / x.norm(dim=1, keepdim=True)
        t = y / x.norm(dim=1, keepdim=True)
        reg = z.T @ z + m.RIDGE * torch.eye(10)
        full = torch.linalg.solve(reg, z.T @ t)
        _, _, vh = torch.linalg.svd(
            torch.linalg.cholesky(reg).T @ full, full_matrices=False
        )
        for k, (a, w) in factors.items():
            estimated = 2 * a.float().T @ w.float().T
            reference = full @ vh[:k].T @ vh[:k]
            self.assertLess(
                float((estimated - reference).norm() / reference.norm()), 0.002
            )
        self.assertRaises(ValueError, m.solve, x * 0, y, [1])

    def test_gguf_scaling_preserves_original_and_added_directions(self):
        import torch

        torch.manual_seed(4021)

        def sample(k):
            return torch.randn(k, 32).half(), torch.randn(8, k).half()

        original = sample(4)
        other = sample(4)
        for rank in m.LEVELS:
            repair = sample(rank - 4)
            fresh = sample(rank)
            ids, values = m.adapters(
                {0: original, 1: other},
                {0: {rank - 4: repair}, 2: {rank: fresh}},
                {0: rank, 2: rank},
            )
            self.assertEqual(ids, [0, 1, 2])
            result = m.effective(values)
            for (a, w), (b, v) in zip(
                result, [m.narrow.combine(original, repair), other, fresh], strict=True
            ):
                torch.testing.assert_close(a, b)
                torch.testing.assert_close(w, v, rtol=0.001, atol=0.00001)

    def test_feature_sample_covers_first_last_and_context(self):
        ix = m.points([([0] * 9, [10, 2]), ([0] * 12, [10, 11, 12, 13, 14, 2])])
        self.assertEqual(ix[:4], [(0, 3), (0, 6), (0, 8), (0, 9)])
        self.assertEqual(ix[-1], (1, 16))
        self.assertIn((1, 11), ix)
        self.assertEqual(len(set(ix)), 10)

    def test_independent_trials_use_same_base_and_three_adapters(self):
        import rule_anchor_trial as t
        import rule_budget_panel as panel
        import rule_product_alone as products

        self.assertEqual(len({r.model(name) for name in r.ARMS}), 1)
        self.assertEqual(len({r.path(name) for name in r.ARMS}), 3)
        self.assertIn(
            r.job().marker, [v for j in products.jobs(r.ARMS) for v in j.requires]
        )
        for name in r.ARMS:
            self.assertEqual(t.family(name), (r, r.reset))
            self.assertIn(name, panel.ROLES)
            self.assertIn(t.marker(r.PARENT, "direct"), t.job(name, "direct").requires)
            self.assertIn(t.marker(r.reset, "year"), t.job(name, "fresh").requires)
