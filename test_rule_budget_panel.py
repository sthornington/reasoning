from unittest import TestCase

import rule_budget_boundary as z
import rule_budget_panel as p


class Evaluation(TestCase):
    def test_priority_preserves_panel_and_dependencies(self):
        compare = (p.t.handoff.PARENT, *p.t.handoff.ARMS)
        original = list(p.jobs())
        jobs = list(p.jobs(compare))
        self.assertEqual(jobs[:3], original[:3])
        self.assertEqual([j.marker for j in jobs[3:8]], list(map(p.marker, compare)))
        self.assertCountEqual(jobs, original)
        for invalid in [(p.TEACHER,), ("unknown",), compare * 2]:
            self.assertRaises(ValueError, list, p.jobs(invalid))

    def test_panel(self):
        tasks, games = p.panel()
        self.assertEqual((len(tasks), len(games)), (112, 12))
        self.assertEqual(len({q.prompt for q in tasks}), 112)
        self.assertEqual(p.digest((tasks, games)), p.TASKS)
        self.assertRaises(ValueError, p.validate, {"digest": p.PIN, "ids": [[1, 2]]})

    def test_schedule(self):
        start, teacher, during, *rest = p.jobs()
        expected = (
            "slice",
            "shield",
            *p.t.budget.ARMS,
            *p.t.local.ARMS,
            *p.t.handoff.ARMS,
            *p.t.mix.ARMS,
        )
        self.assertEqual([j.marker for j in rest], list(map(p.marker, expected)))
        for role, job in zip(expected, rest, strict=True):
            if role in (*p.t.local.ARMS, *p.t.handoff.ARMS, *p.t.mix.ARMS):
                study, reset = p.t.family(role)
                self.assertIn(study.DONE, job.requires)
                for panel in p.t.live.PANELS:
                    self.assertIn(p.t.marker(reset, panel), job.requires)
        self.assertEqual(teacher.marker, p.marker(p.TEACHER))
        self.assertIn(start.marker, teacher.requires)
        for s in p.t.budget.STUDIES:
            self.assertIn(s.DONE, teacher.requires)
            for arm in s.ARMS:
                self.assertIn(z.a.marker(arm), z.job(arm).requires)
        for job in rest:
            self.assertIn(during.marker, job.requires)
            self.assertIn(teacher.marker, job.requires)

    def test_text_and_tokens(self):
        self.assertEqual(z.flags([3, 2], [3, 2], "x", "x", True), [True] * 3)
        self.assertEqual(z.flags([4, 2], [3, 2], " x ", "x", True), [False, True, True])
        self.assertEqual(z.flags([4], [3, 2], "x", "x", False), [False] * 3)
        self.assertEqual(z.flags([4, 2], [3, 2], "X", "x", True), [False, False, True])
        self.assertRaises(ValueError, z.flags, [3, 2], [3, 2], "X", "x", True)
        self.assertRaises(ValueError, z.flags, [], [3, 2], "", "x", False)

    def test_counts(self):
        items = [
            (stage, skill)
            for stage in z.b.STAGES
            for skill in z.b.SKILLS[2:]
            for _ in range(8)
        ]
        v = {k: [[False, False, False] for _ in items] for k in z.MODES}
        v["close"][0] = [False, True, True]
        v["reserved"][1] = [True, True, True]
        v["reserved"][2] = [False, True, True]
        self.assertEqual(z.scores(items, v)[0][2:], [0, 1, 7, 1, 2, 6, 2, 1])
        self.assertRaises(ValueError, z.scores, items[:-1], v)
