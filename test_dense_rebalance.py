from unittest import TestCase
from unittest.mock import patch

import dense_rebalance_transfer as transfer
import dense_rebalance_trial as deploy

exports = deploy.exports
study = exports.study
p = study.plan


class Reallocation(TestCase):
    def test_cost_and_opposites(self):
        synthetic = [
            {n: (0, 0, list(range(n))) for n in range(10, 33)} for _ in range(26)
        ]
        for budget in p.BUDGETS:
            xs = p.draw(budget)
            self.assertEqual(len(xs), 32)
            self.assertEqual(xs, p.draw(budget))
            baseline = p.physical(budget, [budget] * 26, synthetic)["shape"]
            for x in xs:
                a, b = (p.widths(budget, x, sign) for sign in (-1, 1))
                self.assertTrue(
                    all(i + j == 2 * budget for i, j in zip(a, b, strict=True))
                )
                for group in p.a.PARTS:
                    self.assertEqual(sum(a[i] for i in group), budget * len(group))
                for alloc in (a, b):
                    cfg = p.physical(budget, alloc, synthetic)["shape"]
                    self.assertEqual(cfg["parameters"], baseline["parameters"])
                    self.assertEqual(cfg["payload"], baseline["payload"])
            with self.assertRaises(ValueError):
                p.widths(budget, [1] * 26)

    def test_regression_and_sign(self):
        x = p.draw(23)
        target = [1 if j % 2 else -1 for j in range(26)]
        y = [sum(a * b for a, b in zip(v, target, strict=True)) for v in x]
        b = p.ridge(x, y)
        for col in range(26):
            gradient = p.RIDGE * b[col] + sum(
                r[col] * (sum(z * w for z, w in zip(r, b, strict=True)) - v)
                for r, v in zip(x, y, strict=True)
            )
            self.assertAlmostEqual(gradient, 0)
        losses = [s for v in y for s in (30 - v, 30 + v)]
        with patch.object(
            p.a, "checked", return_value={"peak-23": {"keep": [list(range(23))] * 26}}
        ):
            rec = p.estimates(23, losses)
            self.assertEqual(rec["winner"], losses.index(min(losses)))
            self.assertLess(rec["error"], rec["null_error"])
            for part in p.a.PARTS:
                order = sorted(part, key=lambda j: b[j], reverse=True)
                self.assertEqual(
                    [rec["widths"]["guided"][j] for j in order],
                    [27] * (len(order) // 2) + [19] * (len(order) // 2),
                )
        with self.assertRaises(ValueError):
            p.ridge(x, y[:-1])

    def test_replay_no_drift(self):
        for stage, m in ((study.FIT, 69), (study.CHECK, 10)):
            n = 48
            obs = [[[i, z] for z in [0.0] * n] for i in range(m)]
            obs[-1] = obs[0]
            start = -4 if stage == study.FIT else -3
            obs[start : start + 2] = obs[1:3]
            study.validate(stage, obs, n, m)
            for index in (-1, start):
                moved = obs[:]
                moved[index] = [[2, 0.02]] * n
                with self.assertRaises(ValueError):
                    study.validate(stage, moved, n, m)
            with self.assertRaises(ValueError):
                study.validate(stage, obs[:-1], n, m)
        self.assertEqual(study.parse("RESULT 0 448 0.25\nVERIFIED\n"), [[[448, 0.25]]])
        with self.assertRaises(ValueError):
            study.parse("RESULT 0 448 0.25\n")

    def test_regret_and_leave_out(self):
        self.assertEqual(transfer.pairs([1, 5, 6, 2]), [2, -2])
        self.assertEqual(transfer.score([2, -2], [1, 1]), (1, 2))
        self.assertEqual(transfer.score([-1, 1], [0, 0]), (0, 1))
        x = p.draw(23)
        y = list(range(len(x)))
        pred = transfer.omitted(x, y)
        y[4] += 100
        other = transfer.omitted(x, y)
        self.assertEqual(pred[4], other[4])
        self.assertNotEqual(pred[5], other[5])

    def test_stages_and_rollbacks(self):
        jobs = list(study.jobs())
        for b in p.BUDGETS:
            jobs.append(exports.job(b))
            tasks, play = deploy.stages(b)
            self.assertIsNot(tasks, study.base)
            self.assertIs(play.a, tasks)
            self.assertIsNot(tasks.pack, exports.original)
            self.assertIs(tasks.pack, exports.pack(b))
            for panel in (*deploy.t.PANELS, deploy.PLAY):
                runs = list(deploy.jobs(b, panel))
                jobs.extend(runs)
                self.assertEqual(len(runs), 4)
                for s in runs[:-1]:
                    self.assertIn(s.marker, runs[-1].requires)
                    self.assertIn(exports.job(b).marker, s.requires)
                    self.assertEqual(s.command[:2], ("flock", ".local/gpu.lock"))
                self.assertEqual(runs[-1].command[-1], "restore")
        self.assertEqual(len(jobs), 31)
        self.assertEqual(len({s.key for s in jobs}), 31)
        order = {s.marker: i for i, s in enumerate(jobs)}
        self.assertEqual(len(order), 31)
        for i, s in enumerate(jobs):
            self.assertTrue(all(order.get(v, -1) < i for v in s.requires))
