"""Check work boundaries and the one-batch intervention using the real response controller."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import dense_scale_start as d
import dense_scale_start_report as report


def sample(i, tokens):
    return {
        "index": i,
        "tokens": tokens,
        "tokens_predicted": len(tokens),
        "truncated": False,
        "stop_type": "eos" if tokens[-1] == 2 else "limit",
    }


class Client:
    def __init__(self, script):
        self.script = iter(script)
        self.calls = []

    def request(self, url, body, **kwargs):
        if url == "/detokenize":
            return {"content": "YES"}
        if url != "/completion":
            raise ValueError("Unknown endpoint")
        self.calls.append(body)
        return [sample(i, x) for i, x in enumerate(next(self.script))]


class StartTests(TestCase):
    def replay(self, script, mode, n=1):
        client = Client(script)
        with patch.object(
            d.v.e.pr, "cached", return_value={"direct": {}, "deliberating": {}}
        ):
            data = d.decode(
                client,
                mode,
                [SimpleNamespace(uid=k) for k in range(n)],
                [[1, 17, 100 + k, 34, *d.reserve.END] for k in range(n)],
            )
        return data, client.calls

    def test_early(self):
        for mode in (d.NATIVE, d.SPLIT, d.BACK):
            (rows, steps), calls = self.replay([[[2]], [[57445, 2]]], mode)
            self.assertEqual(steps, [0])
            self.assertEqual(rows, [[0, "YES", 6, True, "early"]])
            self.assertEqual(
                calls[0]["n_predict"], 1 if mode == d.SPLIT else d.reserve.CAP
            )
            self.assertFalse(any("logit_bias" in body for body in calls))

    def test_ban_once(self):
        for mode, n, block in [(d.ONE, 1, [2]), (d.LONG, 16, [2, 35])]:
            (rows, steps), calls = self.replay(
                [[[4] * n], [[5, 2]], [[57445, 2]]], mode
            )
            self.assertEqual(steps, [n + 1])
            self.assertEqual(rows, [[0, "YES", n + 7, True, "early"]])
            self.assertEqual(
                [v["n_predict"] for v in calls], [n, d.reserve.CAP - n, 24]
            )
            self.assertEqual(calls[0]["logit_bias"], [[k, False] for k in block])
            self.assertTrue(all("logit_bias" not in z for z in calls[1:]))
            self.assertEqual(calls[1]["prompt"][0][-n:], [4] * n)
        self.assertRaises(ValueError, self.replay, [[[2]]], d.ONE)
        self.assertRaises(ValueError, self.replay, [[[35] * 16]], d.LONG)

    def test_ordinary_stop_and_mixed_batch(self):
        (rows, steps), _ = self.replay([[[35]], [[57445, 2]]], d.ONE)
        self.assertEqual(steps, [0])
        self.assertEqual(rows[0][-1], "closed")
        (rows, steps), calls = self.replay(
            [[[2], [4]], [[5, 35, 57445, 2]], [[57445, 2]]], d.SPLIT, 2
        )
        self.assertEqual(steps, [0, 2])
        self.assertEqual(len(calls[1]["prompt"]), 1)
        self.assertEqual([r[-1] for r in rows], ["early", "closed"])

    def test_cap(self):
        (rows, steps), calls = self.replay(
            [[[4]], [[4] * (d.reserve.CAP - 1)], [[5] * 24]], d.ONE
        )
        self.assertEqual(steps, [d.reserve.CAP])
        self.assertEqual(rows[0], [0, "", d.reserve.BUDGET, False, "limit"])
        self.assertEqual(len(calls), 3)
        self.assertRaises(
            ValueError, d.work, d.reserve.Reply("", 1, False, "early"), [35]
        )

    def test_schedule(self):
        jobs = list(d.jobs())
        self.assertEqual(len(jobs), 5)
        self.assertTrue(all(x.marker in jobs[-1].requires for x in jobs[:-1]))
        self.assertIn(d.t.student().marker(d.c.RESET, d.t.LONG), jobs[0].requires)

    def test_immediate_requires_no_room_for_work(self):
        rows = [
            [1, "yes", 6, True, "early"],
            [2, "yes", 7, True, "early"],
            [3, "yes", 6, True, "closed"],
            [4, "", 6, True, "early"],
            [5, " ", 6, True, "early"],
            [6, "", 28, False, "early"],
        ]
        self.assertEqual(report.accounting(rows), [6, 1, 6, 28, 59])
