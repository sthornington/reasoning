from collections import Counter
from unittest import TestCase

import dense_three_blind_report as report
from skills_probe import digest

z, q, teacher = report.z, report.q, report.teacher


def oracle(rows):
    mapping = {(v.system, v.user): (v.move or v.target, 1, True) for v in rows}
    opening = [mapping[k] for k in q.first(rows)]
    answers = [(v.target, 1, True) for v in rows if v.move]
    return opening, answers


class IndependentTests(TestCase):
    def setUp(self):
        self.rows = q.panel()

    def test_seed_and_balance(self):
        self.assertEqual(q.build(q.SEED), self.rows)
        self.assertEqual(
            Counter(v.skill for v in self.rows), dict.fromkeys(q.SKILLS, 48)
        )
        self.assertEqual(
            Counter(v.move for v in self.rows),
            {"": 240, "X": 24, "Y": 24, "LOOKUP A": 24, "LOOKUP B": 24},
        )
        for topic in (q.SEARCH, q.READ):
            self.assertEqual(
                sum(v.skill == topic and v.target == "UNKNOWN" for v in self.rows), 16
            )

    def test_unique_transform_and_clue_consistency(self):
        for v in self.rows:
            if v.skill == q.GRID:
                examples, query = v.user.split(". Does it map ")
                source, predicted = query[:-1].split(" to ")
                demo, other = examples.split(" maps ")[1].split(" and ")
                a, b = demo.split(" to ")
                c, d = other.split(" to ")
                keys = [
                    k for k in range(8) if q.twist(a, k) == b and q.twist(c, k) == d
                ]
                self.assertEqual(len(keys), 1)
                self.assertEqual(
                    q.answer(q.twist(source, keys[0]) == predicted), v.target
                )
        self.assertEqual(q.twist("123/456/789", 1), "741/852/963")
        self.assertEqual(q.twist("123/456/789", 4), "321/654/987")
        for x, y, i, j in q.riddle_pairs():
            self.assertNotEqual(i, j)
            for clues, winner in ((x, i), (y, j)):
                for k in range(3):
                    true = sum((k == idx if flag else k != idx) for idx, flag in clues)
                    self.assertEqual(true == 1, winner == k)

    def test_oracle_and_both_branches(self):
        opening, answers = oracle(self.rows)
        self.assertEqual(len(opening), 288)
        rest = q.advance(self.rows, opening)
        self.assertEqual(len(set(rest)), 96)
        scores = q.score(self.rows, opening, answers)
        for skill in q.SKILLS:
            self.assertEqual(tuple(map(len, report.sets(scores, skill))), (48, 24, 48))

    def test_no_observation_before_valid_action(self):
        opening, answers = oracle(self.rows)
        stopped = [(s, n, False) for s, n, _ in opening]
        self.assertEqual(q.advance(self.rows, stopped), [])
        for s in q.INTERACTIVE:
            self.assertEqual(
                tuple(map(len, report.sets(q.score(self.rows, stopped, []), s))),
                (0, 0, 0),
            )
        bad = [("unavailable", 1, True)] * len(opening)
        self.assertEqual(q.advance(self.rows, bad), [])
        self.assertRaises(ValueError, q.score, self.rows, bad, answers)
        self.assertRaises(ValueError, q.score, self.rows, opening, answers[:-1])

    def test_no_answer_leakage(self):
        opening, _ = oracle(self.rows)
        changed = [x._replace(target="arbitrary") for x in self.rows]
        self.assertEqual(q.first(changed), q.first(self.rows))
        self.assertEqual(q.advance(changed, opening), q.advance(self.rows, opening))
        for skill in (q.PLAY, q.SEARCH):
            rows = [x for x in self.rows if x.skill == skill]
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(a.user, b.user)
                self.assertEqual(a.move, b.move)
                self.assertNotEqual(q.follow(a), q.follow(b))
        reading = [x for x in self.rows if x.skill == q.READ]
        for s, r in zip(
            [x for x in self.rows if x.skill == q.SEARCH], reading, strict=True
        ):
            self.assertIn(s.observation, r.user)
            self.assertEqual(s.target, r.target)

    def test_teacher_request_binding(self):
        a, b = oracle(self.rows)

        def bind(keys, answers):
            return [[digest(k), *x] for k, x in zip(keys, answers, strict=True)]

        doc = {
            "opening": bind(q.first(self.rows), a),
            "follow": bind(q.advance(self.rows, a), b),
            "seconds": [1] * 16,
        }
        data = teacher.validate(teacher.DIRECT, doc, True)
        self.assertEqual(len(data[0]), 336)
        doc["follow"][0][0] = "wrong"
        self.assertRaises(ValueError, teacher.validate, teacher.DIRECT, doc, True)
        doc["follow"] = doc["follow"][1:]
        self.assertRaises(ValueError, teacher.validate, teacher.DIRECT, doc, True)

    def test_disabled_detector(self):
        raw = bytes([127]) * z.fit.export.reader.SIZE
        p = z.fit.OFFSET
        end = p + z.fit.ROW.size
        result = z.silence(raw)
        self.assertEqual(result[:p], raw[:p])
        self.assertEqual(result[end:], raw[end:])
        self.assertEqual(result[p:end], bytes(z.fit.ROW.size))
        self.assertRaises(ValueError, z.silence, raw[:-1])
        self.assertEqual(z.fit.binary(z.OFF), z.fit.binary(z.fit.BASE))

    def test_opening_format_and_selection(self):
        a, _ = oracle(self.rows)
        self.assertEqual(report.openings(a, q.MATH), (48, 48, 48, 48))
        self.assertEqual(report.openings(a, q.PLAY), (24, 24, 24, 24))
        a[0] = (" YES ", 2, False)
        a[1] = ("NO extra", 3, True)
        a[2] = ("NO" if a[2][0] == "YES" else "YES", 1, True)
        self.assertEqual(report.openings(a, q.MATH), (48, 47, 46, 45))
        self.assertRaises(ValueError, report.openings, a[:-1], q.MATH)

    def test_controls_and_retention(self):
        a, b = oracle(self.rows)
        results = q.score(self.rows, a, b), a, b, 1.0
        blank = [("", 1, True)] * len(a)
        empty = q.score(self.rows, blank, []), blank, [], 1.0, 2.0
        lines = report.compare(
            {("direct", "teacher"): results, ("intact", z.fit.BASE): empty}
        )
        self.assertIn(
            "| intact | replay | arithmetic | direct | 48 | 0 | 48 | 0 | 24 | 0 |",
            lines,
        )
        self.assertIn("| direct | teacher | lookup | 48 | 48 | 32 | 16 | 24 |", lines)
        self.assertEqual(
            report.interval(set(), report.sets(results[0], q.GRID)[0]),
            (48, 0, -48, -48, -48),
        )

    def test_original_checkpoint_control(self):
        from types import SimpleNamespace

        s = report.source
        engine = SimpleNamespace(
            thinking=False,
            generate=lambda rows, b: [("", 0, True), ("", 24, False), ("YES", 1, True)],
        )
        model = s.FullModel(engine)
        self.assertEqual(
            model.generate([1, 2, 3], 24),
            [("", 1, True), ("", 24, False), ("YES", 2, True)],
        )
        self.assertRaises(ValueError, model.generate, [], 25)
        self.assertEqual(s.stage().marker(teacher.DIRECT), s.DONE)
        self.assertNotEqual(teacher.marker(teacher.DIRECT), s.DONE)
        self.assertEqual(s.stage().config(teacher.DIRECT)["source"], s.SOURCE)
        self.assertEqual(s.job().requires, (teacher.job().marker,))

    def test_graph(self):
        jobs = [*z.jobs(), teacher.job()]
        self.assertEqual(len({j.marker for j in jobs}), 27)
        self.assertEqual(len({j.key for j in jobs}), 27)
        self.assertEqual(len(set(report.milestones())), 28)
        for c in z.MODELS:
            final = next(j for j in jobs if j.marker == z.marker(c, z.fit.RESET))
            self.assertIn(z.marker(c, z.OFF), final.requires)
        self.assertIn(z.fit.marker("joint64", z.fit.RESET), teacher.job().requires)
