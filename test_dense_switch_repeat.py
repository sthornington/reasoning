import re
import unittest

import dense_switch_repeat as x


class TestRepeat(unittest.TestCase):
    def test_fresh_draw(self):
        for seed in (348, 729):
            rows = x.generate(seed)[x.s.TEST]
            self.assertEqual(len(rows), 384)
            self.assertEqual(len({q.group for q in rows}), 32)
            for q in rows:
                if q.kind == "reword":
                    y, op, z = re.search(
                        r"Box \w+ holds (\d+) liters\. Is the volume in box \w+ (below|at or above) (\d+) liters",
                        q.prompt,
                    ).groups()
                else:
                    y, op, z = re.search(
                        r"weighs (\d+) kg\. .* weigh (less than|at least) (\d+) kg",
                        q.prompt,
                    ).groups()
                truth = (int(y) < int(z)) == (op in ("less than", "below"))
                self.assertEqual(q.answer, x.s.CODES[q.code][int(not truth)])
                self.assertEqual(y == z, q.kind == "equal" and q.side == 1)
                self.assertEqual(len(y) == 3, q.kind == "hundreds")

    def test_lock(self):
        self.assertNotEqual(x.panel().SEAL, x.s.SEAL)
        self.assertEqual(x.panel().study.__defaults__, (x.SEAL,))
        self.assertEqual(x.student().s, x.panel())
        self.assertEqual(x.teacher().s, x.panel())
        self.assertNotEqual(x.student().ROOT, x.v.old.ROOT)
        self.assertNotEqual(x.teacher().ROOT, x.a.f.teacher.ROOT)
        for mode in (x.v.SHORT, x.v.LONG):
            jobs = list(x.jobs(mode))
            for job in jobs:
                self.assertIn(x.SEAL, job.requires)
                self.assertIn(x.a.READY, job.requires)
            self.assertTrue(all(t.marker in jobs[-1].requires for t in jobs[:-1]))

    def test_group_losses(self):
        import dense_switch_repeat_report as rr

        qs = x.generate(912)[x.s.TEST]
        rows = [[q.uid, q.answer, 2, True, "direct"] for q in qs]
        got = rr.outcomes(qs, {"rows": rows})
        self.assertEqual(got["all"][0], [384, 384, 192, 384, 64, 64, 64, 64, 64, 32])
        bad = qs[0].group
        rows[0][3] = False
        got = rr.outcomes(qs, {"rows": rows})
        self.assertNotIn(bad, got["all"][1]["groups"])
        self.assertEqual(got["all"][0][-1], 31)
        self.assertNotIn(qs[0].uid, got["all"][1]["replies"])
        self.assertEqual(len(got[qs[0].kind][1]["replies"]), 95)

    def test_margin_reversal(self):
        import dense_switch_boundary_report as br

        for q in x.generate(48)[x.s.TEST][:48]:
            expected = 1 if q.answer in ("YES", "A") else -1
            direction = 1 if q.direction else -1
            code = -1 if q.code == "ba" else 1
            u = [0, expected * direction * code, direction * code]
            arms = {
                k: [v, 0, 0, 0, v, 0]
                for k, v in zip(br.b.MODES, (0, expected, -expected), strict=True)
            }
            self.assertEqual(br.score(q, u, arms), [1, 1, 1, 1, 1, 1, 0, 4])
            u[1] *= -1
            self.assertEqual(br.score(q, u, arms), [0, 1, 0, 1, 0, 0, 0, 4])

    def test_guard(self):
        import numpy as np

        import dense_switch_quiet as h

        rng = np.random.default_rng(51)
        cases = rng.normal(size=(6, 16))
        guards = rng.normal(size=(4, 16))
        weights = rng.normal(size=(16, 2))
        updated = h.adjust(cases, guards, weights)
        np.testing.assert_allclose(cases @ updated, cases @ weights)
        np.testing.assert_allclose(guards @ updated, 0, atol=1e-9)
        with self.assertRaises(ValueError):
            h.adjust(cases, cases, weights)

    def test_guard_files(self):
        import dense_switch_quiet_trial as q

        a, b, t = [q.panel(k) for k in q.MODES]
        self.assertIs(a, t)
        self.assertNotEqual(a.ROOT, b.ROOT)
        self.assertEqual(b.stage().s.SEAL, x.SEAL)
        self.assertEqual(a.stage().s.SEAL, x.s.SEAL)
        for which in q.MODES:
            jobs = list(q.jobs(which))
            self.assertTrue(all(v.marker in jobs[-1].requires for v in jobs[:-1]))
            self.assertTrue(all(q.h.READY in v.requires for v in jobs))

    def test_tool_config_names_are_reserved(self):
        from unittest.mock import patch

        import dense_switch_quiet_trial as q

        b = q.panel(q.TOOLS)
        with patch.object(b, "read", return_value={"digest": "fake"}):
            stamp = b.stamp()
        self.assertEqual(stamp["quiet_panel"], q.FIRST)
        self.assertFalse(
            {"panel", "mode", "bytes", "role", "adapter", "model"} & stamp.keys()
        )

    def test_isolated_recorder(self):
        import dense_switch_repeat_trace as t

        z = t.stage()
        self.assertEqual(z.SPLITS, (t.s.TEST,))
        self.assertEqual(z.TOTAL, 384)
        self.assertEqual(z.reader().SIZE, 384)
        self.assertEqual(t.r.reader().SIZE, 672)
        self.assertNotEqual(t.r.marker(t.c.BASE), z.marker(t.c.BASE))

    def test_step_partition(self):
        import dense_switch_steps as d

        a, b, all_ids = map(d.ids, d.MODES)
        self.assertEqual((len(a), len(b)), (192, 192))
        self.assertEqual(sorted(a + b), all_ids)
        self.assertEqual(max(all_ids), 383)
        self.assertTrue(all(i + 4 in b for i in a))
        self.assertTrue(all(i % 8 < 4 for i in a))
        self.assertEqual(d.capture().reader().SIZE, 768)
        self.assertEqual(d.r.reader().SIZE, 672)
        with self.assertRaises(ValueError):
            d.ids("test")

    def test_step_isolation(self):
        import dense_switch_steps_trial as t

        z = t.experiment()
        for k in t.MODES:
            b = z.panel(k)
            self.assertNotEqual(b.ROOT, t.prior.panel(k).ROOT)
            self.assertEqual(b.stage().t.deployment, t.d.deployment)
            self.assertEqual(b.stage().s.SEAL, t.prior.panel(k).stage().s.SEAL)
            jobs = list(t.jobs(k))
            self.assertEqual(len(jobs), 4)
            self.assertTrue(
                all(
                    t.d.READY in job.requires and job.command[-3] == t.SCRIPT.name
                    for job in jobs
                )
            )
            self.assertTrue(all(a.marker in jobs[-1].requires for a in jobs[:-1]))

    def test_quarter_reasoning_guards(self):
        import dense_switch_reason as r

        jobs = list(r.jobs())
        self.assertEqual(len(jobs), 2)
        self.assertEqual(r.ORDER, ("guard-quarter", "quarter"))
        self.assertEqual(len({u.marker for u in jobs}), 2)
        for job, m in zip(jobs, r.ORDER, strict=True):
            self.assertIn(r.stage().tool_marker(r.c.W, m), job.requires)
            self.assertIn(r.stage().tool_marker(r.c.W, r.previous.RELOAD), job.requires)
            for width in r.j.WIDTHS:
                self.assertIn(
                    r.compact.stage().marker(width, r.t.t.u.PACK), job.requires
                )
        with self.assertRaises(ValueError):
            r.key(r.j.WIDE, "quarter")
