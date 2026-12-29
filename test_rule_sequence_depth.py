"""Check blind joint selection and deployment dimensions without private examples."""

import unittest

import rule_joint_fit as fit
import rule_sequence_depth as d
import rule_sequence_larger as f


class DepthTest(unittest.TestCase):
    def test_additive_grid(self):
        # Additive data must give exactly the same prediction by either rule.
        costs = {p: sum(p) for p in d.seq.PAIRS}
        for n, size in ((4, 1540), (8, 12936)):
            grid = d.predictions(costs, n)
            self.assertEqual(len(grid), size)
            for k, (a, b) in grid.items():
                self.assertAlmostEqual(a, b)
                self.assertEqual(len(k), n)
                self.assertEqual(len(set(k).intersection(d.WIDE)), 2)
            controls = d.proposals(costs, n)
            self.assertFalse(
                set(map(tuple, controls["random"])).intersection(
                    map(tuple, controls["paired"] + controls["additive"])
                )
            )
            self.assertEqual(controls, d.proposals(costs, n))

    def test_nonadditive(self):
        costs = dict.fromkeys(d.seq.PAIRS, 0.0)
        costs[6, 8] = 4.0
        grid = d.predictions(costs, 4)
        self.assertEqual(grid[(6, 7, 8, 11)][1], 1.0)
        self.assertGreater(grid[(6, 7, 11, 14)][0], grid[(6, 7, 11, 14)][1])
        self.assertRaises(ValueError, d.predictions, costs, 6)

    def test_no_check_or_random_selection(self):
        plan = {
            str(n): d.proposals({p: sum(p) for p in d.seq.PAIRS}, n) for n in d.DEPTHS
        }
        panels = [[[k, [], [3, 2]] for k in d.seq.inputs.KINDS]] * 2
        ref = [[[3, 0, 0], [2, 0, 0]] for _ in panels[0]] * 2

        def measure(held):
            order = []

            def query(i, v):
                order.append((i, tuple(v)))
                kl = 0 if v in plan[str(len(v))]["random"] else sum(v) * 0.01
                if i:
                    kl = held
                return [[[3, kl, 1], [2, kl, 1]] for _ in panels[i]]

            data = d.experiment(plan, panels, ref, query)
            self.assertEqual(order, sorted(set(order), key=order.index))
            self.assertEqual([v for v, _ in order], sorted(v for v, _ in order))
            for n in d.DEPTHS:
                self.assertNotIn(
                    data["winners"][str(n)]["export"], plan[str(n)]["random"]
                )
            return data["winners"]

        self.assertEqual(measure(0), measure(1))

    def test_size_and_native(self):
        layouts = {
            k: sorted([*d.WIDE[:2], *d.REGULAR[: n - 2]]) for k, n in f.ARMS.items()
        }
        meta = {
            k: {"bytes": 1000 - n, "parameters": fit.expected(n), "sha256": k}
            for k, n in f.ARMS.items()
        }
        ctrl = {f"low{n}": {**meta[k], "sha256": str(n)} for k, n in f.ARMS.items()}
        f.validate(layouts, meta, ctrl)
        rec = meta["sequence4"]
        rec["bytes"] += 1
        self.assertRaises(ValueError, f.validate, layouts, meta, ctrl)
        rec["bytes"] -= 1
        bad = {**layouts, "sequence4": list(d.REGULAR[:4])}
        self.assertRaises(ValueError, f.validate, bad, meta, ctrl)
        panel = [[["logic", [], [1, 2]]]] * 2
        values = [[[1, 0.0, 1.0], [2, 0.0, 1.0]]] * 2
        data = {
            "winners": {str(n): {"export": layouts[k]} for k, n in f.ARMS.items()},
            "rows": [{d.seq.key_for(v): values[:1] for v in layouts.values()}] * 2,
        }
        results = {k: [values, [1.0, 3.0]] for k in ("intact", *f.ARMS)}
        self.assertEqual(
            f.summary(panel, values, data, results)["sequence4"], [4, 4, 0.0, 0.0, 2.0]
        )
        results["sequence4"][1][0] = float("nan")
        self.assertRaises(ValueError, f.summary, panel, values, data, results)
