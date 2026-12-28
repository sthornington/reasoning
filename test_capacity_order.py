"""Matched name, display order and missing-card controls."""

import unittest
from unittest.mock import Mock, patch

import campaign
import capacity_native as native
import capacity_order as o


def trial(reply):
    prompts = []
    responses = []
    for i, missing in enumerate(o.g.book.TOPICS):
        names = tuple(o.g.book.TOPICS[(i + j) % 12] for j in (1, 2))
        for above in (False, True):
            for order in (names, names[::-1]):
                for target in (*names, missing):
                    key = (missing, above, target, order)
                    prompts.append((key, None))
                    responses.append([reply(missing, target, order), 8, True])
    return o.counts(o.outcomes(prompts, responses))


class Order(unittest.TestCase):
    def test_true_switch_and_strict_spelling_are_separate(self):
        for separator in (" ", ""):
            out = trial(
                lambda absent, key, order, sep=separator: (
                    "FACT " + key
                    if key == absent
                    else "WEB" + sep + o.g.book.MONTHS[key]
                )
            )
            self.assertEqual(out["database"], 48)
            self.assertEqual(out["strict"], 96 if separator else 0)
            self.assertEqual(out["whole"], 12)
            self.assertEqual(out["both"], 48)
            self.assertEqual(out["follows"], 48)
            self.assertEqual(out["distracted"], 0)

    def test_copying_does_not_pass_selection(self):
        for index, label in enumerate(("first", "last")):
            out = trial(
                lambda absent, key, order, pos=index: (
                    "WEB " + o.g.book.MONTHS[order[pos]]
                )
            )
            self.assertEqual(out[label], 48)
            self.assertEqual(out["strict"], 48)
            self.assertEqual(out["database"], 0)
            self.assertEqual(out["both"], 0)
            self.assertEqual(out["whole"], 0)
            self.assertEqual(out["distracted"], 48)
        out = trial(lambda absent, key, order: "NO")
        self.assertEqual(out["other"], 48)
        self.assertEqual(out["strict"], 0)

    def test_order_jobs_follow_replays(self):
        plan = list(campaign.plan())
        for k, j in zip(o.FILES, o.jobs(o.FILES), strict=True):
            self.assertEqual(plan.count(j), 1)
            self.assertEqual(j.requires, (o.s.marker(k),))
            self.assertTrue(
                any(m.marker == o.s.marker(k) for m in plan[: plan.index(j)])
            )

    def test_native_order_trials_are_separate_from_training(self):
        plan = list(campaign.plan())
        for role, j in zip(native.ROLES, native.jobs(), strict=True):
            self.assertEqual(plan.count(j), 1)
            self.assertEqual(j.marker, native.marker(role))
            self.assertFalse(any(j.marker in item.requires for item in plan))
            self.assertEqual(
                j.command[0], "./vllm-run" if role == "teacher" else "./torch-run"
            )

    def test_same_prompts_at_longer_direct_limit(self):
        plan = list(campaign.plan())
        for k, job in zip(native.ROLES, native.jobs(extended=True), strict=True):
            self.assertEqual(plan.count(job), 1)
            self.assertNotEqual(job.marker, native.marker(k))
            self.assertEqual(job.marker, native.marker(k, extended=True))
            self.assertIn("--extended", job.command)
            self.assertEqual(
                native.config(k, extended=True), {**native.config(k), "limit": 96}
            )
        panel = o.panel()
        replies = [["", 96, False]] * len(panel)
        scores = o.counts(o.outcomes(panel, replies, limit=96))
        self.assertEqual((scores["strict"], scores["database"]), (0, 0))
        self.assertRaises(ValueError, o.outcomes, panel, replies)
        replies[0] = ["WEB", 96, False]
        self.assertRaises(ValueError, o.outcomes, panel, replies, limit=96)

    def test_direct_dense_replies_use_generated_tokens_and_include_stop(self):
        def generate(prompts, cap, traces):
            traces.extend([[1], list(range(cap))])
            return [("parsed", 1, True), ("cut", cap, False)]

        engine = Mock(generate=generate)
        engine.tok.decode.return_value = " WEB "
        ids = [[1], [2]]
        with (
            patch.object(native, "TOKENS", o.digest(ids)),
            patch.object(o.g.e.pr, "tokenize", return_value={"direct": ids}),
        ):
            result = native.generate(
                engine, "student", native.config("student"), [None, None]
            )
        self.assertEqual(result, [["WEB", 2, True], ["", 24, False]])
        teacher = Mock()
        teacher.generate.return_value = [("WEB", 2, True), ("cut", 24, False)]
        self.assertEqual(
            native.generate(teacher, "teacher", native.config("teacher"), [None, None]),
            result,
        )
