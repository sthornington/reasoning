"""Check the branch point, accounting and identity of naturally closed replies."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import reasoning_guard as g
import reserved_replay as r
from width_study import read


class Reserve(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(r.CAP + len(r.END) + r.LIMIT, 768)
        self.assertEqual(r.split([21, 2]), ("early", [21]))
        self.assertEqual(r.split([35, 21, 2]), ("closed", []))
        self.assertEqual(r.split([21] * (r.CAP - 1) + [35, 2]), ("closed", []))
        self.assertEqual(r.split([21] * r.CAP + [35, 2]), ("limit", [21] * r.CAP))
        self.assertRaises(ValueError, r.split, [21])

    def test_replay_never_sees_late_tokens_and_keeps_closed(self):
        class Fake:
            def request(self, path, body, timeout=1):
                if path == "/detokenize":
                    return {"content": "0"}
                self.body = body
                return [
                    {
                        "index": i,
                        "tokens": [44, 2],
                        "stop_type": "eos",
                        "truncated": False,
                        "tokens_predicted": 2,
                    }
                    for i in range(len(body["prompt"]))
                ]

        class NoResponse:
            def generate(self, prompts, budget):
                return [("", 0, True)] * len(prompts)

        with TemporaryDirectory() as tmp, patch.object(g, "ROOT", Path(tmp)):
            g.evaluate(NoResponse(), "test", "fp", "deliberating")
            control = read(Path(tmp) / "test/deliberating.json")
            prompts = [(g.DIRECT, q.prompt) for q in g.questions()]
            dest = Path(tmp) / "replay.json"
            client = Fake()
            fake = SimpleNamespace(
                client=client, slots=12, ids={p: [34] for p in prompts}
            )
            capture = r.Branches()
            self.assertFalse(capture.replay(fake, control, "fp", dest))
            self.assertFalse(dest.exists())
            for i, p in enumerate(prompts):
                if i == 0:
                    ids = [45] * r.CAP + [35, 100, 2]
                elif i == 1:
                    ids = [57, 2]
                else:
                    ids = [35, 2]
                control["rows"][i]["length"] = len(ids) - 1
                capture.add(p, ids)
            with patch("portable_reasoning.cached", return_value={"direct": {}}):
                self.assertTrue(capture.replay(fake, control, "fp", dest))
            self.assertEqual(
                client.body["prompt"], [[34] + [45] * r.CAP + r.END, [34, 57] + r.END]
            )
            self.assertEqual(capture.states, {})
            result = read(dest)
            self.assertEqual(result["rows"][0]["branch"], "limit")
            self.assertEqual(result["rows"][1]["length"], 2 + len(r.END) + 2)
            self.assertEqual(result["rows"][2]["branch"], "closed")
            result["rows"][2]["length"] = 100
            with self.assertRaisesRegex(ValueError, "natural"):
                r.checked(result, control, "fp")


class Compression(unittest.TestCase):
    def test_match_on_teacher_cases(self):
        from trace_deploy import MODELS

        original = MODELS["source"]
        target = MODELS["mixed_3072"]
        teacher = {1: True, 2: True, 3: False, 4: False, 5: True}
        trials = {original: ({1, 2, 3}, 100), target: ({1, 4, 5}, 60)}
        lines = r.compression(trials, teacher)
        self.assertIn("| 60 | 40.00% | 1 | 2 | 2 | 1 | 1 |", lines[-2])
        self.assertRaises(ValueError, r.compression, trials, {1: True})
