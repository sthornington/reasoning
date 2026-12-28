"""Keep the pre-deadline state and strict answer budget fixed."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import stream_stop as stop


class Deadline(unittest.TestCase):
    def test_prefix_and_suffix_budget(self):
        ids = [7] * stop.CAP
        self.assertIsNone(stop.open_prefix(ids[:-1]))
        self.assertIsNone(stop.open_prefix(ids[:-1] + [35]))
        self.assertEqual(stop.open_prefix(ids + [35]), ids)
        tok = SimpleNamespace(
            eos_token_id=2,
            decode=lambda x, **kw: "".join({5: "A", 35: "[/THINK]"}[i] for i in x),
        )
        self.assertEqual(stop.decode(tok, [5, 2, 11], "replay"), ("", 742, True))
        self.assertEqual(stop.decode(tok, [35, 5, 2], "replay"), ("A", 743, True))
        self.assertEqual(stop.decode(tok, [5, 2], "close"), ("A", 743, True))
        self.assertEqual(stop.decode(tok, [5, 2], "response"), ("A", 745, True))
        self.assertEqual(stop.decode(tok, [5] * 24, "response"), ("", 768, False))
        self.assertRaises(ValueError, stop.decode, tok, [5] * 25, "response")

    def test_scoring(self):
        cases = stop.s.questions()
        native = {
            "rows": [
                {
                    "uid": q.uid,
                    "domain": q.domain,
                    "correct": i >= 2,
                    "pred": q.answer if i >= 2 else "",
                    "length": 768 if i < 2 else 50,
                    "done": i >= 2,
                }
                for i, q in enumerate(cases)
            ],
            "seconds": 2.5,
            "peak": 123,
            "digest": stop.digest(cases),
        }
        tok = SimpleNamespace(
            eos_token_id=2,
            decode=lambda x: "[/THINK]Response:" if len(x) == 3 else "[/THINK]",
        )
        prompts = [q.uid for q in cases]
        cache = {p: [i, 34] for i, p in enumerate(prompts)}
        calls = []

        def finish(engine, ids, mode):
            calls.append(ids)
            return [
                (cases[i].answer if mode == "close" else "", 747, True)
                for i in range(len(ids))
            ]

        with (
            patch.object(stop.s.r, "cached", return_value=cache),
            patch.object(stop, "finish", side_effect=finish),
        ):
            data = stop.branch(
                SimpleNamespace(tok=tok),
                prompts,
                native,
                [[9] * v["length"] for v in native["rows"]],
            )
        self.assertEqual(calls, [[[0, 34] + [9] * 741, [1, 34] + [9] * 741]] * 3)
        result = stop.score(native, data)
        saved = json.loads(json.dumps(data))
        self.assertEqual(stop.record_digest(saved), stop.digest(data))
        self.assertEqual(stop.score(native, saved), result)
        saved["branches"]["close"]["replies"][0][0] += "!"
        self.assertNotEqual(stop.record_digest(saved), stop.digest(data))
        self.assertEqual(len(result["native"][1]), 13)
        self.assertEqual(len(result["close"][1]), 14)
        self.assertEqual(result["close"][2], 2)
        self.assertEqual(result["response"][2], 0)
        self.assertNotIn("traces", data)
        data["indices"].append(0)
        self.assertRaises(ValueError, stop.score, native, data)

    def test_queue(self):
        import campaign

        jobs = list(campaign.plan())
        order = {v.key: i for i, v in enumerate(jobs)}
        self.assertEqual(len(jobs), len(order))
        for role in stop.s.tr.SIZES:
            for native, branch in zip(stop.s.jobs(role), stop.jobs(role), strict=True):
                self.assertLess(order[native.key], order[branch.key])
                self.assertIn(native.marker, branch.requires)
