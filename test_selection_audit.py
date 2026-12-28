"""Independent checks on splitting by skill, local selection, and donor controls."""

import unittest

import selection_audit as a
import selection_matched as m


def example(depth=8):
    return {
        "cut": [4.0] * 16,
        "energy": [1.0] * 16,
        "layers": {
            str(i): [[1.0 if i % 2 else 4.0] * 16, [4.0] * 16] for i in range(depth)
        },
    }


class SelectionAudit(unittest.TestCase):
    def test_matched_gains_balance_three_included_splits(self):
        target = "balance"
        cfg = {"plans": m.plans(example(26))}
        plan = cfg["plans"]
        plan[target]["selected"] = plan[target]["quiet"]
        values = {"cut": [4.0] * 32, "energy": [1.0] * 32, "losses": {}}
        for seq in m.sites(plan):
            higher = seq[0] % 2 if len(seq) == 4 else not seq[0] % 2
            values["losses"][m.code(seq)] = [4.0 if higher else 1.0] * 32
        idx = m.groups("A")[target]
        self.assertEqual(
            m.compare(plan, values, target, idx, "selected", False), (0, 1, 1)
        )
        self.assertEqual(
            m.compare(plan, values, target, idx, "selected", True), (1, 0, -1)
        )
        expected = {k: values for k in m.PANELS}
        m.verify(cfg, expected)
        values["losses"].popitem()
        self.assertRaises(ValueError, m.verify, cfg, expected)
        self.assertRaises(ValueError, m.verify, cfg, {"A": values})

    def test_sensitivity_preserves_equal_skill_weight(self):
        plan = m.plans(example(26))
        plan["balance"]["selected"] = plan["balance"]["quiet"]
        vals = {"cut": [4.0] * 32, "energy": [1.0] * 32, "losses": {}}
        for seq in m.sites(plan):
            vals["losses"][m.code(seq)] = [1.0 if seq[0] % 2 else 4.0] * 32
        low, high, _ = m.sensitivity(plan, vals, "A", False)
        self.assertAlmostEqual(low, 0)
        self.assertAlmostEqual(high, 0)
        missing = m.groups("A")["balance"][0]
        for seq in m.sites(plan):
            if seq[0] % 2:
                vals["losses"][m.code(seq)][missing] = 25.0
        low, high, positive = m.sensitivity(plan, vals, "A", False)
        self.assertLess(low, -0.2)
        self.assertAlmostEqual(high, 0)
        self.assertEqual(positive, 0)

    def test_matched_dependencies(self):
        import campaign

        jobs = list(campaign.plan())
        order = {job.key: i for i, job in enumerate(jobs)}
        for n in (24, 14):
            job = m.job(n)
            self.assertIn(a.x.marker(n), job.requires)
            self.assertLess(order[a.x.job(n).key], order[job.key])

    def test_held_out_values_have_no_effect_on_choices(self):
        src, dst = example(), example()
        groups = list("abcd") * 4
        for i in range(8):
            src["layers"][str(i)][0] = [1.0 if not i % 2 else 4.0] * 16
            for j, k in enumerate(groups):
                if k == "b":
                    dst["layers"][str(i)][0][j] = 100.0 if i % 2 else 0.0
        results = dict(a.folds(dst, 8, groups, src))
        self.assertEqual([v[0] for v in results["b"]["selected"]], [1, 3, 5, 7])
        self.assertEqual([v[1] for v in results["b"]["selected"]], [-8] * 4)
        self.assertEqual([v[1] for v in results["b"]["borrowed"]], [2] * 4)
        self.assertEqual([v[0] for v in results["a"]["selected"]], [0, 2, 4, 6])
        self.assertRaises(ValueError, list, a.folds(dst, 8, groups, example(10)))
        self.assertRaises(ValueError, list, a.folds(dst, 8, groups[:-1]))

    def test_replication_uses_locked_layers_and_new_values(self):
        data = example()
        again = {
            "cut": [9.0] * 32,
            "energy": [1.0] * 32,
            "layers": {
                str(i): [[4.0 if i % 2 else 1.0] * 32, [4.0] * 32] for i in range(8)
            },
        }
        initial, details = a.audit("A", data, 8)
        self.assertEqual(len(details), 4)
        self.assertIn("| A | Quiet | 0 | 0 | 0 | +0.00000 | 16 | 0 |", initial)
        repeated, _ = a.audit("A", data, 8, repeat=again)
        self.assertIn("| A | Quiet | 0 | 16 | 16 | +2.00000 | 0 | 16 |", repeated)
        again["layers"]["0"][0].pop()
        self.assertRaises(ValueError, a.audit, "A", data, 8, repeat=again)
