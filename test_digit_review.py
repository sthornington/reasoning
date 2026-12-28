"""The reviewer sees only the model's own draft through its penultimate digit."""

import unittest
from unittest.mock import patch

import digit_review as v


class Review(unittest.TestCase):
    def test_prompts_and_fallback(self):
        q = [28, 34]
        t = [9, 35, 1032, 1049, 1050, 1051, 2]
        self.assertEqual(v.request(q, t, "123", True), q + t[:-2])
        for text, done in (
            ("123", False),
            ("124", True),
            ("-123", True),
            ("3", True),
            ("one", True),
        ):
            self.assertIsNone(v.request(q, t, text, done))
        self.assertEqual(v.revise("123", [1055, 2]), "127")
        for ids in ([1055], [1055, 1055], [1055, 2, 2], [2], [35, 2]):
            self.assertEqual(v.revise("123", ids), "123")

    def test_scoring_rejects_other_edits(self):
        fake = [("", "", "")] * 400 + [("", "", "51"), ("", "", "35")]
        rec = {
            "draft": ["50", "35"],
            "draft_seconds": 1,
            "eligible": [0, 1],
            "small": {"texts": ["50", "35"], "seconds": 0.1},
            "units-real": {"texts": ["51", "35"], "seconds": 0.2},
        }
        data = dict.fromkeys(v.CONDITIONS, rec)
        with patch.object(v.d.c, "prompts", return_value=fake):
            self.assertEqual(v.score(data)["unaided"]["units-real"], ({0, 1}, {0}, {0}))
            rec["units-real"]["texts"][1] = "55"
            self.assertRaises(ValueError, v.score, data)
            rec["units-real"]["texts"][1] = "35"
            rec["eligible"] = [1]
            self.assertRaises(ValueError, v.score, data)


class Teacher(unittest.TestCase):
    def test_keeps_pairs_local_to_each_panel(self):
        import digit_teacher as t

        qs = t.cases()
        records = [{"uid": q.uid, "pred": q.answer, "n": 4, "done": True} for q in qs]
        records[1]["pred"] = "wrong"
        records[402].update(pred="", done=False)
        a, b = t.score(records, qs)
        self.assertEqual((len(a[0]), len(a[1])), (399, 199))
        self.assertNotIn(0, a[1])
        self.assertIn(0, b[1])
        self.assertNotIn(1, b[1])
        self.assertRaises(ValueError, t.score, records[::-1], qs)
        records[402]["pred"] = "unfinished"
        self.assertRaises(ValueError, t.score, records, qs)

    def test_repeated_questions_are_disjoint(self):
        import campaign
        import digit_teacher as t

        questions = t.cases()
        self.assertEqual(len({q.prompt for q in questions}), 800)
        jobs = {j.key: j for j in campaign.plan()}
        self.assertIn(v.SECOND, jobs["review-repeat"].requires)
        self.assertIn(v.REPEAT, t.job().requires)
