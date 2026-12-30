from unittest import TestCase

import rule_budget_boundary as z
import rule_budget_panel as p


class Evaluation(TestCase):
    def test_independent_riddle_key_and_position_credit(self):
        cases = [q for q in p.panel()[0] if q.domain == "riddle"]
        rows = [
            {"uid": q.uid, "done": True, "pred": q.answer.upper(), "correct": True}
            for q in cases
        ]
        self.assertEqual(p.riddle_counts(cases, rows), [16] * 5)
        a = cases[0].answer
        rows[0].update(pred=a[0] + ("z" if a[1] != "z" else "y") + a[2], correct=False)
        self.assertEqual(p.riddle_counts(cases, rows), [16, 16, 15, 16, 15])
        rows[0].update(pred="", done=False)
        self.assertEqual(p.riddle_counts(cases, rows), [15] * 5)
        rows[0].update(correct=True)
        self.assertRaises(ValueError, p.riddle_counts, cases, rows)

    def test_completed_and_truncated_misses_have_separate_credit(self):
        def entry(uid, done=True, correct=True, length=3):
            return {
                "uid": uid,
                "domain": "rule",
                "done": done,
                "correct": correct,
                "length": length,
            }

        teacher = [entry(i) for i in range(4)]
        teacher.extend([entry(4, True, False), entry(5, False, False, 8)])
        student = [
            entry(5),
            entry(4),
            entry(3, False, False),
            entry(2, False, False, 8),
            entry(1, True, False),
            entry(0),
        ]
        self.assertEqual(
            p.completion(student, teacher, 8)["rule"], [3, 1, 1, 1, 1, 3, 1, 1, 23]
        )
        self.assertRaises(ValueError, p.completion, student[1:], teacher, 8)
        self.assertRaises(ValueError, p.completion, student, teacher, 7)

    def test_overlap_requires_the_same_teacher_success(self):
        self.assertEqual(
            p.overlap(
                {1, 2, 3, 4, 5, 6}, {1, 2, 5, 7}, {2, 3, 4}, {1, 2, 4, 7}, {2, 3, 5}
            ),
            [6, 2, 2, 1, 1, 1, 1],
        )
        self.assertEqual(p.transfer({}), [])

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
            *p.t.center.ARMS,
            *p.t.contrast.ARMS,
            *p.t.port.ARMS,
            *p.t.groups.ARMS,
            *p.t.gates.ARMS,
            *p.t.pull.ARMS,
            *p.t.sites.ARMS,
            *p.t.slope.ARMS,
            *p.t.calc.ARMS,
            *p.t.tradeoff.ARMS,
            *p.t.paired.ARMS,
            *p.t.spaces.ARMS,
            *p.t.math_guard.ARMS,
            *p.t.compact.ARMS,
            *p.t.compact_math.ARMS,
            *p.t.vote.ARMS,
        )
        self.assertEqual([j.marker for j in rest], list(map(p.marker, expected)))
        for role, job in zip(expected, rest, strict=True):
            if role in (
                *p.t.local.ARMS,
                *p.t.handoff.ARMS,
                *p.t.mix.ARMS,
                *p.t.center.ARMS,
                *p.t.contrast.ARMS,
                *p.t.port.ARMS,
                *p.t.groups.ARMS,
                *p.t.gates.ARMS,
                *p.t.pull.ARMS,
                *p.t.sites.ARMS,
                *p.t.slope.ARMS,
                *p.t.calc.ARMS,
                *p.t.tradeoff.ARMS,
                *p.t.paired.ARMS,
                *p.t.spaces.ARMS,
                *p.t.math_guard.ARMS,
                *p.t.compact.ARMS,
                *p.t.compact_math.ARMS,
                *p.t.vote.ARMS,
            ):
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
