from collections import Counter
from unittest import TestCase

import rule_card_fresh as fresh
import rule_card_interaction as i
import rule_card_live as live

g = i.grid


class GridTests(TestCase):
    def test_command_transitions(self):
        import rule_card_live_report as report

        before = {
            "missing": {1, 2, 3, 4},
            "absent": {5, 6},
            "malformed": {4, 5},
            "correct": {1, 2, 3},
            "database": {1},
            "web": set(),
        }
        after = dict(
            before, malformed={3}, correct={1, 2, 4}, database={1, 2, 4}, web={5}
        )
        self.assertEqual(report.transition(before, after), (2, 2, 1, 2, 2, 1, 2, 1, 1))
        for wrong in (dict(after, missing={1}), dict(after, malformed={1})):
            self.assertRaises(ValueError, report.transition, before, wrong)

    def test_unedited_reference(self):
        self.assertEqual(live.base(fresh.RERUN), "repeat")
        work = fresh.job(fresh.RERUN)
        self.assertIn(fresh.marker("intact-plain"), work.requires)
        self.assertIn(fresh.c.fresh.marker(fresh.t.j.wide.MODEL), work.requires)
        a, b = {"uid": 1, "length": 2}, {"uid": 2, "length": 3}
        previous = {"rows": [a, b]}
        current = {"rows": [a, dict(b, length=4)]}
        self.assertEqual(fresh.agreement(previous, current, "rows"), "1 of 2")
        for wrong in ([a], [a, a], [b, a]):
            self.assertRaises(
                ValueError, fresh.agreement, previous, {"rows": wrong}, "rows"
            )

    def test_design(self):
        data = list(g.design())
        self.assertEqual(len(data), g.N)
        self.assertEqual(len(set(data)), g.N)
        for k in range(0, len(data), 4):
            block = data[k : k + 4]
            self.assertEqual(len({v[2:] for v in block}), 1)
            self.assertEqual([a != b for a, b, *_ in block], [False, True, True, False])
            self.assertEqual(len({(a, b) for a, b, *_ in block}), 4)
            self.assertEqual(len({a for a, *_ in block}), 2)
            self.assertEqual(len({b for a, b, *_ in block}), 2)
            for a, b, *_, fixed in block:
                self.assertNotIn(fixed, (a, b))
        for j in (0, 1):
            self.assertEqual(
                Counter((v[j], v[0] != v[1]) for v in data),
                {(name, flag): 40 for name in range(6) for flag in (False, True)},
            )

    def test_interaction(self):
        import numpy as np

        main = np.array([2.0, 9.0, 5.0, 12.0])[:, None]
        match = np.array([-1.0, 1.0, 1.0, -1.0])[:, None]
        self.assertTrue(np.array_equal(i.transform(main, 4), main))
        self.assertTrue(np.array_equal(i.transform(main + match, 4), main + 4 * match))
        self.assertTrue(np.array_equal(i.transform(main + match, 1), main + match))
        self.assertRaises(ValueError, i.transform, main[:3], 4)
        self.assertRaises(ValueError, i.transform, main, 0)

    def test_reference(self):
        import numpy as np

        rng = np.random.default_rng(2743)
        x = rng.normal(size=(32, 9))
        margin = rng.normal(size=32)
        labels = np.tile([-2.0, 1.0, 1.0, -2.0], 8)
        regs = i.w.p.PENALTY * (x * x).sum(1).mean() * np.eye(9)
        fits = i.solve(x, margin)
        self.assertEqual(tuple(fits), i.ARMS)
        for k, y, gain in [
            ("grid-match", labels - margin, 4),
            ("grid-plain", labels - margin, 1),
            ("grid-lift", np.where(labels > 0, 4.0, 0.0), 1),
            ("grid-mid", -0.5 - margin, 4),
        ]:
            z = i.transform(x, gain)
            expect = np.linalg.solve(
                z.T @ z + regs, z.T @ i.transform(y[:, None], gain)
            )
            self.assertTrue(np.allclose(fits[k], expect.ravel()))
        self.assertRaises(ValueError, i.solve, x, margin[:-1])
        self.assertRaises(ValueError, i.solve, x[:-4], margin[:-4])
        self.assertRaises(ValueError, i.solve, x * 0, margin)
        self.assertFalse(np.allclose(fits["grid-match"], fits["grid-sign"]))

    def test_dependencies(self):
        self.assertIn(g.DONE, i.job().requires)
        self.assertIn(g.trace.marker(g.BASE), g.job().requires)
        self.assertRaises(ValueError, i.path, "grid-restored")
        for task in live.PANELS:
            back = live.job("grid-restored", task)
            for k in i.ARMS:
                job = live.job(k, task)
                self.assertIn(i.DONE, job.requires)
                self.assertIs(live.provider(k), i)
                self.assertIn(job.marker, back.requires)
            for k in fresh.GRID:
                self.assertIn(back.marker, fresh.job(k).requires)

    def test_actual_sites(self):
        import numpy as np

        import rule_card_shift as shift

        for k in i.INTACT:
            self.assertEqual(live.base(k), "repeat")
            self.assertIn(i.manifest("repeat"), live.job(k, "year").requires)
            self.assertNotIn(i.DONE, live.job(k, "year").requires)
            self.assertNotEqual(i.path(k), i.path(k.replace("intact", "grid")))
            for panel in live.PANELS:
                back = live.job("intact-restored", panel)
                self.assertIn(live.job(k, panel).marker, back.requires)
        self.assertIn(g.capture("repeat"), i.job("repeat").requires)
        self.assertNotEqual(g.job().marker, g.job("repeat").marker)
        self.assertRaises(ValueError, g.folder, "missing")
        scores = np.array([[2.0, 3.0, 1.0, 0.0], [-2.0, 0.0, -1.0, -3.0]])
        feats = np.eye(2)
        head = np.eye(4)
        a = np.array([[2.0, -1.0]])
        b = np.array([[1.0], [0.0], [0.0], [0.0]])
        self.assertTrue(
            np.allclose(shift.addition(feats, scores, head, a, b), [2.0, -1.0])
        )
        b[2, 0] = 3
        self.assertTrue(
            np.allclose(shift.addition(feats, scores, head, a, b), [-2.0, -1.0])
        )
        self.assertRaises(ValueError, shift.addition, feats, scores, head, a, b.T)

    def test_exchange(self):
        import rule_card_shift as shift

        self.assertEqual(len(shift.subsets(True)), 48)
        self.assertFalse(set(shift.subsets(False)) & set(shift.subsets(True)))
        scores = {"original": [-4.0] * 480 + [-2.0] * 96, "x": [1.0] * 480 + [3.0] * 96}
        means, totals = shift.forecast(scores, "x", False)
        self.assertEqual(means, [-4.0, -2.0, 1.0, 3.0])
        self.assertEqual(totals, [0, 0, 0, 48])
        scores["x"] = [3.0] * 480 + [5.0] * 96
        self.assertEqual(shift.forecast(scores, "x", True)[1], [0, 48, 48, 48])

    def test_post_lookup_errors(self):
        import rule_card_live_report as r

        cat = {"m": {"magnitude": 7.3}}
        q = {
            "card": "2",
            "name": "x",
            "above": True,
            "need": "both",
            "month": "m",
            "condition": "wrong",
        }
        ask = ["facts", "x", 4]
        web = ["web", "m", 4]
        end = ["answer", "YES 2 7.3", 6]
        for turns, reason in [
            ([ask, web, end], "database"),
            ([ask, web, ["answer", "NO 2 7.3", 6]], "verdict"),
            ([ask, web, ["answer", "NO 3 7.3", 6]], "citation"),
            ([ask, web, ["cutoff", "", 24]], "invalid_end"),
            ([ask, end], "next"),
            ([ask, web, ask], "extra"),
        ]:
            self.assertEqual(r.classify(q, turns, cat), reason)
        self.assertEqual(
            r.classify({**q, "need": "catalog"}, [ask, web, end], cat), "extra"
        )
        self.assertEqual(
            r.classify({**q, "need": "web"}, [web, end], cat, "web"), "web"
        )
        self.assertRaises(ValueError, r.classify, {**q, "need": "web"}, [web, end], cat)
        self.assertRaises(ValueError, r.classify, q, [web, end], cat)
        found = {("x", "wrong", True)}
        hits = {"correct": found, "database": found}
        groups = r.failures([q], [{"actions": [ask, web, end]}], cat, hits)
        self.assertEqual(sum(map(len, groups.values())), 0)
        self.assertRaises(
            ValueError, r.failures, [q], [{"actions": [ask, end]}], cat, hits
        )

    def test_three_cuts(self):
        import rule_gap_factor as f

        t = live.t
        self.assertEqual(
            set(f.CELLS["plus13"]) & set(f.CELLS["plus17"]), set(f.CELLS["low2"])
        )
        self.assertEqual(
            set(f.CELLS["plus13"]) | set(f.CELLS["plus17"]), set(f.CELLS["low4"])
        )
        self.assertIn(f.DONE, f.test_job().requires)
        for k in f.ARMS:
            self.assertIs(t.study(k), f)
            for task in t.TASKS:
                self.assertIn(f.DONE, t.job(k, task).requires)

    def test_follow_up_targets(self):
        import numpy as np

        f = live.follow
        labels = ["YES", "NO", "WEB"] * 6
        topics = np.repeat(np.arange(6), 3).tolist()
        scores = np.zeros((18, 4))
        scores[:, 1] = 2
        scores[:, 2] = 1
        y = f.targets(scores, labels, topics)
        self.assertTrue(np.allclose(y[:, 0], [-3.0, -3.0, 0.0] * 6))
        self.assertTrue(np.allclose(y[:, 1], [0.5, -2.5, 0.0] * 6))
        self.assertEqual(np.sum(y[:, 1] != y[:, 2]), 6)
        self.assertRaises(ValueError, f.targets, scores, labels, topics[:-1])
        self.assertIn(f.TRACE, f.job().requires)
        for k in f.ARMS:
            self.assertEqual(live.base(k), "repeat")
            self.assertIn(f.DONE, live.job(k, "direct").requires)
            self.assertIn(
                live.job(k, "direct").marker,
                live.job("follow-restored", "direct").requires,
            )

    def test_projected_update(self):
        import numpy as np

        f = live.follow
        rng = np.random.default_rng(134)
        prompts = rng.normal(size=(5, 25))
        history = rng.normal(size=(9, 25))
        goals = rng.normal(size=(9, 3))
        a = f.solve(history, prompts, goals)
        for k in ("follow-match", "follow-stop", "follow-sign"):
            self.assertTrue(np.allclose(prompts @ a[k], 0))
            self.assertTrue(np.allclose(a[k][:, 0], a["follow-match"][:, 0]))
        self.assertEqual(a["follow-stop"].shape, (25, 1))
        self.assertGreater(np.linalg.norm(prompts @ a["follow-loose"]), 0.01)
        self.assertRaises(ValueError, f.solve, history, prompts, goals[:5])

    def test_suffix(self):
        import rule_card_guard as guard

        rows = [[0, 16, 2, 1], [1, 18, 1, 9], [2, 23, 3, 4]]
        flags = [("x", 0), ("y", 1), ("z", 0)]
        self.assertEqual(guard.indices(rows, flags), ([0, 3, 5], [1, 2, 6, 7, 8], [4]))
        self.assertRaises(ValueError, guard.indices, rows[::-1], flags)
        self.assertRaises(ValueError, guard.indices, rows, flags[:2])
        self.assertIn(guard.p.DONE, guard.job().requires)
        for name in guard.ARMS:
            self.assertEqual(live.base(name), "repeat")
            self.assertIn(guard.DONE, live.job(name, "year").requires)
            self.assertIn(
                live.marker(name, "direct"),
                live.job("guard-restored", "direct").requires,
            )

    def test_suffix_projection(self):
        import numpy as np

        import rule_card_guard as guard

        rng = np.random.default_rng(2034)
        opening = rng.normal(size=(4, 19))
        suffix = rng.normal(size=(8, 19))
        a = rng.normal(size=(19, 2))
        protected, free = guard.project(opening, suffix, a)
        self.assertTrue(np.allclose(opening @ protected, opening @ a))
        self.assertGreater(np.linalg.norm(opening @ (a - free)), 1e-3)
        for fitted in (protected, free):
            self.assertLess(np.linalg.norm(suffix @ fitted), np.linalg.norm(suffix @ a))
        self.assertRaises(ValueError, guard.project, opening, suffix, a[1:])

    def test_unseen_positions(self):
        import numpy as np

        import rule_card_external as e

        self.assertIn(e.guard.DONE, e.job().requires)
        self.assertIn(g.trace.marker("repeat"), e.job().requires)
        x = np.ones((576, 3))
        x[:96] = 1e9
        x[96:, 0] = 0
        before = np.array([[0, 1.0, 0]])
        after = np.array([[10.0, 1.2, 0.0]])
        ratios = e.ratios(x, before, after)
        self.assertEqual(len(ratios), 4)
        self.assertTrue(np.allclose(list(ratios.values()), 0.2))
        self.assertRaises(ValueError, e.ratios, x[:-1], before, after)
