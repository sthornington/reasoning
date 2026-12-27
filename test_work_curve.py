"""Verify alignment, post-close exclusion, missing controls and replay accounting."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import portable_reasoning as pr
import reasoning_guard as g
import reserved_replay as rr
import work_curve as w
from width_study import read


class CurveTests(unittest.TestCase):
    def test_boundaries_and_incomplete(self):
        c = w.Capture()
        for i, (seq, n) in enumerate(
            [
                ([41] * 95 + [35, 76, 2], 0),
                ([41] * 96 + [35, 76, 2], 96),
                ([41] * 383 + [2], 96),
                ([41] * 384 + [35, 2], 384),
                ([41] * 768, 384),
            ]
        ):
            c.add(i, seq)
            self.assertEqual(c.prefix[i], [41] * n)
        self.assertRaises(ValueError, c.add, 1, [2])
        branches = rr.Branches(c)
        with patch.object(rr, "validate"):
            self.assertFalse(branches.replay(None, {}, "x", None))
        self.assertFalse(c.prefix)

    def test_every_request_and_outcome(self):
        qs = g.questions()
        capture = w.Capture()
        tokens = [
            [50000 + i] * 384 + [35, 67000, 2]
            if i < 4 or i == 32 or i == 33
            else [50000 + i] * 96 + [35, 68000, 2]
            if i in (4, 5, 6)
            else [2]
            for i in range(len(qs))
        ]
        ids = {(g.DIRECT, q.prompt): [12000 + i, 34] for i, q in enumerate(qs)}
        calls = []

        class Fake:
            def request(self, path, body, timeout=1):
                if path == "/detokenize":
                    return {"content": qs[body["tokens"][0] - 50000].answer}
                calls.extend(body["prompt"])
                return [
                    {
                        "index": j,
                        "tokens": [p[-4], 2] if len(p) > 5 else [2],
                        "stop_type": "eos",
                        "tokens_predicted": 2 if len(p) > 5 else 1,
                        "truncated": False,
                    }
                    for j, p in enumerate(body["prompt"])
                ]

        class Blank:
            def generate(self, inputs, budget):
                return [("", 0, True)] * len(inputs)

        with (
            TemporaryDirectory() as tmp,
            patch.object(pr, "cached", return_value={"direct": {}}),
        ):
            root = Path(tmp)
            g.evaluate(Blank(), "test", "fp", "deliberating", root=root)
            control = read(root / "test/deliberating.json")
            for q, r, seq in zip(qs, control["rows"], tokens, strict=True):
                r["length"] = len(seq) - 1
                capture.add(q.uid, seq)
            dest = root / "result.json"
            direct = pr.Portable(Fake(), 12, "direct")
            capture.replay(
                SimpleNamespace(ids=ids, slots=12), direct, control, "fp", dest
            )
            self.assertFalse(capture.prefix)
            data = read(dest)
            self.assertNotIn(
                "50000", dest.read_text().split('"rows":')[1].split('"checksum"')[0]
            )
            index = w.checked(data, control, "fp")
            self.assertEqual(len(calls), 224 + (3 * 6 + 4) + (3 * 4 + 4))
            self.assertEqual(len(index), len(calls))
            self.assertCountEqual(
                calls[:224], [ids[g.DIRECT, q.prompt] + w.END for q in qs]
            )
            for p in calls[224:]:
                self.assertIn(len(p), [96 + 5, 384 + 5])
                self.assertEqual(p[-3:], w.END)
                self.assertEqual(len(set(p[2:-3])), 1)
                self.assertNotIn(67000, p)
                self.assertNotIn(68000, p)
            self.assertEqual(
                calls[224:227],
                [[12000, 34] + [50000 + i] * 96 + w.END for i in range(3)],
            )
            self.assertEqual(index[96, qs[0].uid, "own"], ("right", True))
            self.assertEqual(index[384, qs[0].uid, "swap"], ("mate", False))
            self.assertNotIn((96, qs[6].uid, "own"), index)
            self.assertNotIn((384, qs[32].uid, "unrelated"), index)
            from work_curve_report import summarize

            fixed, swap = summarize("stub", data, index, control)
            self.assertEqual(
                fixed[2], "| stub | 384 | 3 | 0 | 3 | 3 | 0 | 6 | 0 | 0 | 0 |"
            )
            self.assertEqual(
                swap[4], "| stub | 384 | Paired | 6 | 0 | 0 | 0 | 6 | 3 | 6 | 0 | 0 |"
            )
            self.assertEqual(swap[5].split("|")[4].strip(), "4")
            self.assertRaises(ValueError, w.checked, data, control, "wrong")
            data["rows"][-1][3] = qs[0].uid
            self.assertRaises(ValueError, w.checked, data, control, "fp")
            data["checksum"] = w.digest((data["spec"], data["available"], data["rows"]))
            self.assertRaises(ValueError, w.checked, data, control, "fp")

    def test_double_reversal_requires_correct_start_and_different_text(self):
        from work_curve_report import reversals

        pairs = [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")]
        index = {}
        for a, b in pairs:
            for i in (a, b):
                index[96, i, "own"] = ("right", True)
                index[96, i, "swap"] = ("mate", False)
                index[96, i, "unrelated"] = ("other", False)
        index[96, "c", "own"] = ("other", True)
        index[96, "e", "swap"] = ("mate", True)
        index[96, "g", "unrelated"] = ("mate", False)
        index[96, "h", "unrelated"] = ("mate", False)
        self.assertEqual(reversals(index, pairs, 96), (4, 3, 2, 2, 1, 1, 1, 1))
        del index[96, "g", "unrelated"], index[96, "h", "unrelated"]
        self.assertEqual(reversals(index, pairs, 96), (4, 2, 1, 1, 0, 0, 1, 1))

    def test_only_registered_q4_models(self):
        self.assertEqual(len(w.candidates()), 12)
        self.assertLessEqual(
            {"traced_contrast_5120", "traced_unrelated_5120"}, w.candidates().keys()
        )
        self.assertLessEqual(w.candidates().keys(), rr.variants().keys())
