import unittest

import position_choice as a


class PositionTest(unittest.TestCase):
    def test_missing_v_present(self):
        cat = {v: {"id": "local", "magnitude": 7.1} for v in a.l.book.MONTHS.values()}
        qs = a.panel()
        prompts = a.prompts(cat)
        self.assertEqual(len(qs), 144)
        groups = {}
        answers = []
        for q, (_, message) in zip(qs, prompts, strict=True):
            key = (q["name"], q["above"], q["slot"])
            groups.setdefault(key, {})[q["visible"]] = message.splitlines()
            answers.append({"uid": q["uid"], "tokens": 6, "action": a.target(q, cat)})
        self.assertEqual(len(groups), 72)
        for k, pair in groups.items():
            self.assertEqual(
                [
                    i
                    for i, (p, q) in enumerate(
                        zip(pair[True], pair[False], strict=True)
                    )
                    if p != q
                ],
                [1 + k[2]],
            )
        self.assertEqual([s["both"] for s in a.score(answers, cat)], [24] * 3)
        for q, v in zip(qs, answers, strict=True):
            if q["slot"] == 0:
                v["action"] = ["facts", q["name"]]
        summary = a.score(answers, cat)
        self.assertEqual(
            summary[0], {"ask": 24, "answer": 0, "extra": 24, "correct": 0, "both": 0}
        )
        answers[0]["uid"] = "lost"
        self.assertRaises(ValueError, a.score, answers, cat)
