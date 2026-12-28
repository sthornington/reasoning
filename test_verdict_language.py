import unittest

import verdict_language as l


class Comparator(unittest.TestCase):
    def test_citation(self):
        q = {"card": "123", "verdict": "YES", "value": 3.2}
        for answer, expected in [
            ("YES 123 3.2", "right"),
            ("YES 124 3.2", "citation"),
            ("NO 123 3.2", "verdict"),
            ("YES", "invalid"),
        ]:
            self.assertEqual(l.evaluate_text(q, answer, True), expected)
        self.assertEqual(l.evaluate_text(q, "YES 123 3.2", False), "cut")

    def test_shared_questions(self):
        qs = []
        for year in (2023, 2024):
            for style in (0, 1):
                for hi in (False, True):
                    for i in range(12):
                        for op in l.FORMS:
                            qs.append(
                                {
                                    "year": year,
                                    "style": style,
                                    "high": hi,
                                    "subject": i,
                                    "op": op,
                                    "uid": str(len(qs)),
                                }
                            )
        scores = l.score(
            [[q["uid"], "citation" if q["op"] == "below" else "right", 6] for q in qs],
            qs,
        )
        self.assertEqual(scores[2023, 1, "less than"], [48, 48, 12])
        self.assertEqual(scores[2024, 0, "below"], [48, 24, 0])
        self.assertEqual(len(list(l.jobs())), len(l.FILES))
