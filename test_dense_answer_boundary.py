import unittest
from unittest.mock import patch

import dense_answer_boundary as b


class MockDecode:
    def __init__(self, results):
        self.results = iter(results)
        self.calls = []

    def complete(self, prompts, budget):
        self.calls.append((prompts, budget))
        return next(self.results)

    def decode(self, result, budget):
        ids = result["tokens"]
        return result["text"], len(ids) - int(ids[-1] == 2), ids[-1] == 2


class AnswerBoundary(unittest.TestCase):
    def test_example_close_must_be_inside_system_message(self):
        raw = [1, 17, 20, 18, 3, 91, 4, 34]
        example = [1, 17, 20, 34, 50, 35, 18, 3, 91, 4, 34]
        self.assertTrue(b.matched(raw, example))
        self.assertFalse(b.matched(raw, example[:-1] + [35, 34]))
        self.assertFalse(b.matched(raw, example[:-3] + [90, 4, 34]))
        self.assertFalse(b.matched(raw, [1, 17, 20, 35, 50, 34, *raw[3:]]))

    def test_paths_do_not_read_future(self):
        closed = {"tokens": [35, 12, 2], "text": "YES"}
        early = {"tokens": [13, 2], "text": ""}
        late = {"tokens": [18] * b.reserve.CAP + [35, 16, 2], "text": "NO"}
        answer = {"tokens": [18, 2], "text": "NO"}
        first = MockDecode([[closed, early, late]])
        second = MockDecode([[answer] * 3, [answer] * 2])
        prompts = [[x, 34] for x in range(3)]
        rows = b.generation(first, second, prompts)
        self.assertEqual([x["state"] for x in rows], ["closed", "early", "limit"])
        self.assertEqual(rows[0][b.RESERVED], rows[0][b.FREE])
        self.assertEqual(second.calls[0][0], [x + b.reserve.END for x in prompts])
        self.assertEqual(
            second.calls[1][0],
            [
                prompts[1] + [13] + b.reserve.END,
                prompts[2] + [18] * b.reserve.CAP + b.reserve.END,
            ],
        )
        self.assertEqual(rows[1][b.RESERVED][2], 2 + len(b.reserve.END) + 2)
        with patch.object(b.v, "COUNT", 3):
            b.validate(rows)
            with self.assertRaisesRegex(ValueError, "did not replay"):
                b.validate(rows, [[], [], []])
            rows[2][b.RESERVED][2] += 32
            with self.assertRaises(ValueError):
                b.validate(rows)

    def test_enrollment(self):
        jobs = tuple(b.jobs())
        self.assertEqual(len(jobs), 5)
        self.assertEqual(jobs[1].marker, b.marker(b.v.SMALL, b.NATIVE))
        self.assertTrue(all(b.TOKENS in j.requires for j in jobs[1:]))
        self.assertEqual(len({j.marker for j in jobs}), 5)
