"""Sealed inputs, short generated states, complete triples and paired deployment tests."""

import unittest
from collections import Counter
from string import ascii_uppercase
from unittest.mock import patch

import route_letters as visible
import route_memory as memory
from depth_fit import FIT
from relay_study import DIRECT, panel
from route_memory_report import compare, group
from route_wording import trials

LEX = dict(enumerate(ascii_uppercase, 100))
IDS = {v: k for k, v in LEX.items()}


def oracle(item):
    (_, n, _), _, text, gold = item
    letters = visible.path_letters(text, n)
    tokens = [IDS[letters[step - 1]] for step in (2, 4) if step < n]
    return [*tokens, *memory.CLOSE, IDS[gold]]


class RouteTests(unittest.TestCase):
    def test_intervention_distinguishes_earlier_letters(self):
        from types import SimpleNamespace

        import torch

        engine = SimpleNamespace(
            tok=None, model=SimpleNamespace(lm_head=torch.nn.Linear(4, 128))
        )
        x = torch.tensor([[memory.OPEN, *memory.CLOSE]] * 12)
        y = torch.arange(36).view(3, 12) + 40

        def logits(_, prompts):
            # The test decoder ignores step two and translates step four exactly.
            scores = torch.zeros(12, 128)
            scores[torch.arange(12), prompts[:, 2] + 12] = 5
            return scores

        with (
            patch("route_projection.batches", return_value=[(x, y)]),
            patch("relay_edit.logits", side_effect=logits),
        ):
            data = memory.intervene(engine)
        self.assertEqual(data, [[3, 0, 10, 0, 6]] * 4)

    def test_list_only_changes_output_request(self):
        src = [t for t in trials() if t[4] == "new"]
        for t, q in zip(visible.items(), src, strict=True):
            self.assertEqual(t[:4], q[:4])
            self.assertEqual(t[5].replace(visible.LIST_END, visible.DIRECT_END), q[5])
            self.assertEqual(t[6:], q[6:])
            letters = visible.path_letters(t[5], t[1])
            gold = " ".join(letters)
            for answer, outcome in [
                (gold, "exact"),
                (", ".join(letters), "separator"),
                (gold + " Z", "late"),
                (gold[:-2], "early"),
                ("", "invalid"),
            ]:
                reply = {"answer": answer, "done": True, "tokens": 9}
                self.assertEqual(visible.audit(t, reply), outcome)
                self.assertEqual(visible.score(t, reply)[:2], (outcome == "exact",) * 2)
            bad = " ".join(letters[1:2] + letters[1:])
            reply = {"answer": bad, "done": True, "tokens": 10}
            self.assertEqual(visible.audit(t, reply), "wrong")
            self.assertEqual(visible.score(t, reply)[:2], (True, False))

    def test_teacher_tokens_use_training_rows_only(self):
        rows = [
            {"user": q.prompt, "gold": q.gold, "system": DIRECT} for q in panel(FIT)
        ]
        rows[0]["gold"] = "Z" if rows[0]["gold"] != "Z" else "Q"
        a, b, c = [memory.lessons(rows, k) for k in ("carry", "cycle", "pause")]
        self.assertEqual(a[6]["memory"], rows[0]["gold"] + rows[3]["gold"])
        self.assertEqual(b[6]["memory"], rows[1]["gold"] + rows[4]["gold"])
        self.assertEqual(c[6]["memory"], "XX")
        self.assertEqual(
            Counter(r["memory"] for r in a), Counter(r["memory"] for r in b)
        )
        for arm in (a, b, c):
            self.assertEqual(memory.description(arm)["counts"], [96, 96, 96])
            self.assertEqual([r["gold"] for r in arm], [r["gold"] for r in rows])
        self.assertFalse({r["user"] for r in a} & {t[2] for t in memory.cases()})

    def test_complete_pairs_do_not_credit_partial_routes(self):
        items = memory.cases()
        rows = [
            memory.assess(t, (oracle(t), "eos", len(oracle(t)) + 1), LEX) for t in items
        ]
        with patch.object(memory, "meta", return_value={}):
            state = {"rows": rows, "meta": {}, "probe": [[3, 0, 0, 0, 0]] * 16}
            memory.check(state, 1917, "carry")
            for r in state["rows"]:
                self.assertTrue(r["earlier"] and r["right"])
                self.assertEqual(
                    set(r),
                    {"id", "right", "earlier", "valid", "cut", "tokens", "length"},
                )
            original = group(rows)
            for hits, sets, *_ in original.values():
                self.assertEqual((len(hits), len(sets)), (72, 24))
            rows[0] = memory.assess(items[0], ([], "cap", 24), LEX)
            rows[1] = memory.assess(items[1], ([], "eos", 1), LEX)
            memory.check(state, 1917, "carry")
            self.assertEqual(
                compare(group(rows)[2, False], original[2, False])[:4], (0, 2, 0, 1)
            )
            with self.assertRaises(ValueError):
                memory.check({"rows": rows[::-1], "meta": {}}, 1917, "carry")
            rows[0]["right"] = True
            with self.assertRaises(ValueError):
                memory.check(state, 1917, "carry")

    def test_bad_delimiters_and_wrong_state(self):
        item = next(t for t in memory.cases() if t[0][1] == 5)
        ids = oracle(item)
        self.assertEqual(len(ids), 6)
        for invalid in (
            ids[:-1],
            ids + [ids[-1]],
            [memory.OPEN, *ids],
            [35, *ids],
            ids[3:],
        ):
            self.assertIsNone(memory.parse(invalid, "eos", LEX))
        self.assertIsNone(memory.parse(ids, "cap", LEX))
        ids[:2] = ids[:2][::-1]
        rec = memory.assess(item, (ids, "eos", 7), LEX)
        self.assertTrue(rec["right"])
        self.assertFalse(rec["earlier"])

    def test_dispatch_requires_reloaded_export(self):
        from campaign import plan
        from depth_fit import label
        from width_study import SEEDS

        tasks = {j.key: j for j in plan()}
        for seed in SEEDS:
            for arm in memory.MODELS:
                check = tasks["check-steps-" + label(seed, arm)]
                job = tasks[f"memory-{seed}-{arm}"]
                self.assertIn(check.marker, job.requires)
                self.assertEqual(memory.marker(seed, arm), job.marker)
