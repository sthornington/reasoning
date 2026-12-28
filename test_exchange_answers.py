"""Check question identity, true pair-level changes and dependencies for the new panel."""

import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import exchange_answers as a


class Answers(unittest.TestCase):
    def test_splits_by_direction_and_earlier_success(self):
        parts = a.cross(
            [True] * 4 + [False],
            [False, True, True, False, True],
            [True, False, True, False, False],
            [2] * 5,
            [1, 3, 1, 2, 1],
        )
        self.assertEqual(parts, [[1, 1, 1, 0], [1, 0, 1, 1]])
        self.assertRaises(ValueError, a.cross, [1], [1], [1], [2], [])
        self.assertEqual(a.ratio(0, 1), "0/1")
        self.assertEqual(a.ratio(0, 0), "–")

    def test_panel_recomputes_correctness(self):
        live = a.live
        cases = a.cases()
        requests = live.pr.prompts(cases, [])
        prompts = {q: [i] for i, q in enumerate(requests)}
        cfg = {
            "role": "teacher",
            "mode": "ordinary",
            "batch": 24,
            "cases": a.digest(cases),
            "layouts": a.digest((live.GAME, [])),
            "inputs": a.digest((requests, list(prompts.values()))),
        }
        gold = {q.prompt: q.answer for q in cases}
        gold[cases[3].prompt] = "wrong"

        def generate(qs):
            return [live.reserve.Reply(gold[p], 3, True, "native") for _, p in qs]

        with (
            TemporaryDirectory() as folder,
            patch.object(live, "runner", return_value=nullcontext(generate)),
        ):
            dest = Path(folder) / "trial.json"
            live.run_plan(dest, cfg, panel_inputs=(cases, [], prompts))
            doc = a.read(dest)
            singles, pairs = a.summarize(doc, cfg)
            self.assertEqual((singles, sum(pairs), pairs[1]), (63, 31, False))
            doc["rows"][3]["correct"] = True
            del doc["checksum"]
            doc["checksum"] = a.digest(doc)
            self.assertRaises(ValueError, a.summarize, doc, cfg)
        self.assertRaises(ValueError, a.validate_tokens, list(prompts.values()))

    def test_all_files_have_earlier_controls(self):
        import campaign

        order = {j.key: i for i, j in enumerate(campaign.plan())}
        for task in a.jobs():
            self.assertIn(task.key, order)
        for k in a.FILES[1:]:
            name = "exchange-answer-" + k
            self.assertLess(order["exchange-answer-teacher"], order[name])
            if k in a.x.t.FILES:
                n, _ = a.x.t.role(k)
                self.assertLess(order[a.x.job(n).key], order[name])
                if k != a.arms(n)[0]:
                    self.assertLess(
                        order["exchange-answer-" + a.arms(n)[0]], order[name]
                    )

    def test_call_budget_excludes_mismatched_stopping_rules(self):
        data = {
            "rows": [{"length": 22, "done": True}, {"length": 768, "done": False}],
            "calls": [(1.0, [(22, "early"), (768, "limit")])],
        }
        self.assertEqual(a.usage(data), [790, 0, 1, 1, 1])
        data["calls"] = [(1.0, [(22, "native"), (768, "native")])]
        self.assertEqual(a.usage(data), [790, "–", "–", "–", 1])
        data["calls"] = [(1.0, [(22, "native"), (768, "limit")])]
        self.assertRaises(ValueError, a.usage, data)
        data["rows"][0]["length"] = 21
        self.assertRaises(ValueError, a.usage, data)

    def test_teacher_gains_from_distinct_origins(self):
        def hits(*indices):
            return [i in indices for i in range(32)]

        t = hits(1, 2, 3, 4, 5, 6)
        intact = hits(1, 2, 3, 7)
        cut = hits(1, 4, 7)
        after = hits(2, 4, 5, 7)
        self.assertEqual(a.origins(t, intact, cut, after)[:-1], [3, 2, 1, 1, 2, 2, 1])
        self.assertEqual(a.origins(t, intact, cut, cut)[-2:], [0, "+0 to +0"])
        self.assertEqual(a.origins(hits(), intact, cut, after), [0] * 7 + ["–"])
        self.assertRaises(ValueError, a.origins, t, intact, cut[:-1], after)
        chosen = hits(1, 2, 6, 8)
        quiet = hits(2, 4, 6, 7)
        self.assertEqual(
            a.head_to_head(t, intact, chosen, quiet)[:-1], [2, 1, 1, 1, 1, 0]
        )
        self.assertEqual(a.head_to_head(t, intact, chosen, chosen)[-1], "+0 to +0")
        self.assertEqual(a.head_to_head(hits(), intact, chosen, quiet), [0] * 6 + ["–"])
        self.assertRaises(ValueError, a.head_to_head, t, intact, chosen, quiet[:-1])
