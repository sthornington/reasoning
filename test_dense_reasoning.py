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
