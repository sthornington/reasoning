import unittest
from types import SimpleNamespace

import dense_reasoning_report as z

b, q = z.b, z.q


class Decisions(unittest.TestCase):
    def test_budget(self):
        seen = []

        def generate(prompts, limit):
            seen.append((model.thinking, limit))
            return [("NO", 1, True), ("", limit, False)]

        model = SimpleNamespace(guidance="", generate=generate)
        engine = b.Engine(model)
        for thinking, limit in ((False, 24), (True, 768)):
            engine.thinking = thinking
            self.assertEqual(
                engine.generate([1, 2], limit), [("NO", 2, True), ("", limit, False)]
            )
        self.assertEqual(seen, [(False, 24), (True, 768)])
        with self.assertRaises(ValueError):
            engine.generate([1, 2], 24)
        model.guidance = "extra instructions"
        with self.assertRaises(ValueError):
            b.Engine(model)

    def test_earned(self):
        cases = [c for c in q.panel() if c.skill == q.SEARCH][:2]

        def classify(opening, final):
            out = q.score(cases, opening, final)
            result = z.failures(cases, (out, opening, final, 0))
            return list(result.values())

        a, c = cases
        other = set(z.ROUTES[q.SEARCH]) - {a.move}
        self.assertEqual(classify([(other.pop(), 2, True)], []), [z.ROUTE] * 2)
        self.assertEqual(classify([(a.move, 2, False)], []), [z.LIMIT] * 2)
        self.assertEqual(classify([("A", 2, True)], []), [z.FORMAT] * 2)
        self.assertEqual(
            classify([(a.move, 2, True)], [(a.target, 2, True)] * 2), [z.OK, z.WRONG]
        )
        self.assertEqual(
            classify([(a.move, 2, True)], [(a.target, 2, True), (c.target, 2, True)]),
            [z.OK, z.OK],
        )

    def test_legal(self):
        sample = [r for r in q.panel() if r.skill == q.MATH][:2]
        start = [("UNKNOWN", 2, True), ("NO", 2, False)]
        out = q.score(sample, start, [])
        self.assertEqual(
            list(z.failures(sample, (out, start, [], 1)).values()), [z.FORMAT, z.LIMIT]
        )
        out[q.MATH, 0, 0] = (True, True)
        with self.assertRaises(ValueError):
            z.failures(sample, (out, start, [], 1))

    def test_partition(self):
        goal = {(q.READ, i) for i in range(5)}
        traces = [{(k, i, v): t for k, i in goal for v in [0, 1]} for t in (0, 0)]
        for i in range(5):
            traces[0][q.READ, i, 0] = i
            if i:
                traces[1][q.READ, i, 1] = z.FORMAT
        self.assertEqual(z.partition(goal, traces), [{(q.READ, i)} for i in range(5)])

    def test_identity(self):
        for role in b.ROLES:
            for form in b.FORMS:
                unit = b.stage(role, form)
                self.assertEqual(unit.panel.panel(), b.test.cohort().panel(form))
                self.assertNotEqual(
                    unit.marker(b.LONG), b.test.cohort().reference(form).marker(b.LONG)
                )
        with self.assertRaises(ValueError):
            b.location("teacher", b.FORMS[0], b.DIRECT)

    def test_native_profile(self):
        import dense_reasoning_native as n

        for role in b.ROLES:
            s = b.FORMS[0]
            old = b.stage(role, s)
            trial = n.native(role).stage(role, s)
            self.assertEqual(old.BATCH, 24)
            self.assertEqual(trial.BATCH, 48)
            self.assertEqual(trial.config(b.LONG)["extra_system_guidance"], n.GUIDE)
            self.assertFalse(old.config(b.LONG)["extra_system_guidance"])
            self.assertNotEqual(old.marker(b.LONG), trial.marker(b.LONG))
            self.assertEqual(old.panel.panel(), trial.panel.panel())
        self.assertEqual(n.compressed().stage("sensitive", s).BATCH, n.BATCH)

    def test_no_forced_observation(self):
        import dense_reasoning_rank as contrast

        s = [c for c in q.panel() if c.skill == q.SEARCH][:2]
        self.assertFalse(contrast.decisions(s, [("?", 1, True)], []))
        self.assertFalse(
            contrast.decisions(s, [(s[0].move, 2, True)], [("YES", 2, True)] * 2)
        )
        self.assertEqual(
            len(
                contrast.decisions(
                    s, [(s[0].move, 2, True)], [("YES", 2, True), ("NO", 2, True)]
                )
            ),
            1,
        )


class Deadline(unittest.TestCase):
    def test_budget_boundary(self):
        import dense_reasoning_reserve as v

        short = ("NO", 24, True)
        on_time = ("YES", 744, True)
        for late in [("YES", 745, True), ("YES", 768, False), ("", 768, False)]:
            self.assertEqual(v.decide(short, late), (short, True, 768))
        self.assertEqual(v.decide(short, on_time), (on_time, False, 744))
        self.assertEqual(v.decide(short, ("", 2, True)), (short, True, 26))
        with self.assertRaises(ValueError):
            v.decide(short, ("NO", 760, False))

    def test_live_retry(self):
        import dense_reasoning_live as live

        seen = []

        def generate(prompts, cap):
            seen.append((model.thinking, model.guidance, cap, prompts))
            if model.thinking:
                return [("YES", 743, True), ("", 744, False), ("", 6, True)]
            return [("NO", 1, True), ("", 24, False)]

        model = SimpleNamespace(generate=generate)
        engine = live.Reserve(model, "native")
        self.assertEqual(
            engine.generate([1, 2, 3], 768),
            [("YES", 744, True), ("NO", 746, True), ("", 31, False)],
        )
        self.assertEqual(
            seen, [(True, "native", 744, [1, 2, 3]), (False, "", 24, [2, 3])]
        )

    def test_excludes_interactive_replay(self):
        import dense_reasoning_reserve as reserve

        with self.assertRaises(ValueError):
            reserve.scores([c for c in q.panel() if c.skill == q.PLAY], {}, {}, {})
