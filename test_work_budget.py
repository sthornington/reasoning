"""Fixed-budget writer/reader controls never request an answer during generation."""

import unittest
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import work_budget as b
from skills_probe import digest


def reply(i, token):
    n = max(b.LENGTHS)
    return {
        "tokens": [token] * n,
        "tokens_predicted": n,
        "index": i,
        "truncated": False,
        "stop_type": "limit",
    }


class Budget(unittest.TestCase):
    def test_writer_has_no_labels_or_early_close(self):
        prompts = [[1, 34], [3, 34]]

        class Client:
            def request(self, path, body, timeout):
                assert path == "/completion"
                assert body["prompt"] == prompts
                assert body["logit_bias"] == [[2, False], [35, False]]
                assert body["temperature"] == 0
                return replies

        for replies in (
            [reply(0, 2), reply(1, 4)],
            [reply(1, 5), reply(0, 4)],
            [reply(0, 35), reply(1, 4)],
            [reply(0, 4)],
        ):
            self.assertRaises(ValueError, b.generate, Client(), prompts)
        replies = [reply(0, 9), reply(1, 7)]
        vals = b.generate(Client(), prompts)
        for n in b.LENGTHS:
            self.assertEqual(
                b.replay(prompts, vals, n),
                [prompts[0] + [9] * n + b.END, prompts[1] + [7] * n + b.END],
            )
        self.assertEqual(b.replay(prompts, None, 0), [p + b.END for p in prompts])
        self.assertRaises(ValueError, b.replay, prompts, vals, 0)
        self.assertRaises(ValueError, b.replay, prompts, vals[:1], 96)
        self.assertFalse(b.repetitive(list(range(96))))
        self.assertTrue(b.repetitive([4] * 96))

    def test_crossed_prompts_and_rescore(self):
        qs = b.r.panel()[0][:4]
        prompts = [[i, 34] for i in range(len(qs))]
        cfg = {"models": [{"role": x} for x in b.NAMES]}

        class Client:
            def __init__(self, role):
                self.role = role

            def request(self, path, body, timeout):
                return [
                    reply(i, 70 + b.NAMES.index(self.role))
                    for i, _ in enumerate(body["prompt"])
                ]

        @contextmanager
        def engine(model, stage):
            yield Client(model["role"])

        def answer(direct, inputs, cases):
            return [
                {
                    "uid": q.uid,
                    "domain": q.domain,
                    "done": True,
                    "length": 2,
                    "pred": q.answer,
                    "correct": True,
                }
                for q in cases
            ]

        with (
            patch.object(b, "engine", engine),
            patch.object(b.live.pr, "Portable"),
            patch.object(b, "answer", answer),
        ):
            cells = b.experiment(cfg, prompts, qs)
        stats = b.validate(cells, prompts, qs)
        self.assertEqual(len(stats), 10)
        for w, n in b.conditions():
            for i in range(2):
                expected = [
                    p + [70 + w] * n + b.END if n else p + b.END for p in prompts
                ]
                self.assertEqual(stats[w, i, n]["inputs"], digest(expected))
                self.assertEqual(len(stats[w, i, n]["pairs"]), 2)
        for key, bad in [("writer", 0), ("n", 1), ("inputs", "0" * 64), ("loops", 0)]:
            broken = deepcopy(cells)
            broken[-1][key] = bad
            self.assertRaises(ValueError, b.validate, broken, prompts, qs)
        cells[-1]["rows"][0]["pred"] = "incorrect"
        self.assertRaises(ValueError, b.validate, cells, prompts, qs)
        self.assertRaises(ValueError, b.validate, cells[:4], prompts, qs)
        for k, job in zip(b.FILES, b.jobs(), strict=True):
            self.assertEqual(
                job.requires, (b.r.INPUTS, *(b.z.marker(x) for x in b.FILES[k]))
            )
            self.assertEqual(job.marker, b.marker(k))


if __name__ == "__main__":
    unittest.main()
