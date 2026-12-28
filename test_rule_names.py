"""All permutations must preserve logical roles, including wrong decisions."""

import unittest

import campaign
import rule_names as m
import rule_names_report as rep


class Rotation(unittest.TestCase):
    def test_gate_controls_have_matching_rotation_runs(self):
        jobs = list(campaign.plan())
        for k in m.r.PHYSICAL:
            direct = m.direct.job(k)
            (rotation,) = [t for t in jobs if t.key == "rule-rename-" + k]
            self.assertIn(direct.marker, rotation.requires)
            self.assertLess(jobs.index(direct), jobs.index(rotation))
            self.assertEqual(rotation.marker, m.marker(k))

    def test_reversals_stay_in_one_assignment(self):
        qs = m.questions()
        rows = [
            {"uid": q.uid, "pred": q.answer, "correct": True, "done": True} for q in qs
        ]
        self.assertEqual(rep.reversals(qs, {"rows": rows}), [576, 576, 288])
        rows[96].update(pred="", correct=False, done=False)
        self.assertEqual(rep.reversals(qs, {"rows": rows}), [575, 575, 287])
        rows[97].update(pred="", correct=False, done=False)
        self.assertEqual(rep.reversals(qs, {"rows": rows}), [575, 574, 287])

    def test_exhaustive_and_disjoint(self):
        qs = m.questions()
        self.assertEqual(qs[:96], m.r.validate_cases()["eval"])
        self.assertEqual(len(qs), 1200)
        self.assertFalse(
            {q.prompt for q in qs} & {q.prompt for q in m.r.panels()["train"]}
        )
        self.assertRaises(ValueError, m.marker, "teacher")
        self.assertEqual(len({j.key for j in m.jobs()}), 1 + len(m.FILES))

    def test_name_and_role_signatures(self):
        qs = m.questions()
        rates = {v: i for i, v in enumerate(m.r.NAMES)}

        def evaluate(fun, weight=rates):
            rows = [
                {
                    "uid": q.uid,
                    "done": True,
                    "pred": fun(q) if q.domain == "logic" else "",
                }
                for q in qs
            ]
            return rep.summary(qs, rows, weight)

        self.assertEqual(evaluate(lambda q: q.answer), [[96, 0, 4, 96, 24, 24]] * 12)
        literal = evaluate(lambda q: max(m.roles(q.prompt), key=rates.get))
        self.assertEqual(literal, [[24, 0, 0, 24, 96, 96]] * 12)
        self.assertEqual(evaluate(lambda q: "bad"), [[0, 96, 0, 0, 0, 0]] * 12)

        def next_role(q):
            names = m.roles(q.prompt)
            return names[(names.index(q.answer) + 1) % 4]

        tied = evaluate(next_role, dict.fromkeys(m.r.NAMES, 1))
        self.assertEqual(tied, [[0, 0, 0, 96, 24, 24]] * 12)
        self.assertEqual(rep.comparison(tied, literal), ["+75.00%", 12, 0])
