import unittest

import dense_route_repeat_audit as audit


class FailedReplay(unittest.TestCase):
    def test_exclusion(self):
        a = audit.a
        _, rows = a.cases()
        correct = []
        for _, q, cat, _ in rows:
            answer = f"{a.e.target(q, cat)} {q['card']} {cat[q['month']]['magnitude']}"
            correct.append(["answer", answer, 9])
        trial = {
            "lengths": dict.fromkeys(a.ARMS, [20] * 48),
            "buffers": {"x": 1},
            "seconds": 1,
            "replies": {k: list(correct) for k in a.ORDER},
        }
        self.assertEqual(audit.evaluate(trial, rows), [0, 48, 48, 0, 0])
        trial["replies"]["again"][2] = ["invalid", "", 4]
        self.assertEqual(audit.evaluate(trial, rows), [1, 48, 47, 0, 1])
        trial["lengths"]["other0"] = [21] * 48
        with self.assertRaises(ValueError):
            audit.evaluate(trial, rows)
