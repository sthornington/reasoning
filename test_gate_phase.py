"""The command stage cannot select its own prefix or reuse another work condition."""

import asyncio
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import gate_exchange as exchange
import gate_phase as phase


class Decode:
    def __init__(self, response):
        self.response = response
        self.history = []

    def complete(self, prompts, limit, *, cache_prompt):
        if cache_prompt:
            raise ValueError("Unexpected cache")
        self.history.extend(prompts)
        return [{"tokens": self.response} for _ in prompts]

    def decode(self, result, limit):
        return "OK", len(result["tokens"]) - 1, True


def reader(cache, active):
    x = phase.Reader.__new__(phase.Reader)
    x.long = Decode([10, 11, 35, 99, 2])
    x.direct = Decode([25, 2])
    x.reused = 0
    x.cache = cache
    x.command = active
    x.actions = []
    x.states = Counter()
    return x


class Stages(unittest.TestCase):
    def test_shared_task_changes_exclude_flips(self):
        self.assertEqual(
            phase.shared_changes(({0, 1}, {2, 3}), ({0, 3, 4}, {1, 2})),
            [2, 2, 3, 2, 1, 1, 2],
        )
        self.assertRaises(ValueError, phase.shared_changes, ({0}, {0}), (set(), set()))

    def test_prediction_requires_both_contrasts(self):
        for counts, expected in (
            ((33, 25, 8), "Yes"),
            ((20, 20, 9), "Tie"),
            ((20, 14, 14), "Tie"),
            ((20, 14, 21), "No"),
            ((5, 9, 9), "No"),
        ):
            responses = {
                key: [["facts", i < n, 2] for i in range(72)]
                for key, n in zip(
                    ("Empty", "Base Matched", "Adapted Matched"), counts, strict=True
                )
            }
            self.assertEqual(exchange.prediction(responses), [*counts, expected])
            self.assertEqual(
                exchange.prediction(responses, has_work=False)[-1], "No matched work"
            )

    def test_repeated_command_changes(self):
        def commands(changes):
            return {
                "A": [["answer", x > 0, 3] for x in changes],
                "B": [["answer", x < 0, 3] for x in changes],
            }

        first = commands([1, -1, 1, -1, 0, 0] * 12)
        second = commands([1, -1, -1, 0, 1, 0] * 12)
        self.assertEqual(
            exchange.overlap(first, second, "A", "B"), (12, 12, 12, 24, 12)
        )
        self.assertRaises(
            ValueError, exchange.overlap, commands([1]), commands([0]), "A", "B"
        )

    def test_exchange_control_jobs(self):
        jobs = [exchange.job(k) for k in exchange.FILES]
        self.assertEqual(len({t.marker for t in jobs}), 8)
        for key in exchange.PRIMARY:
            self.assertEqual(
                exchange.marker(key), phase.marker(key).with_name("exchange.json")
            )
        self.assertRaises(ValueError, exchange.marker, "teacher")
        self.assertRaises(ValueError, exchange.marker, "steps", "direct")

    def test_matched_crossover(self):
        sources = {
            "Base": [[8, 9], [1, 2], [3, 4], [5], [6], [7]],
            "Adapted": [[10], [11, 12], [13], [], [15], [16]],
        }
        lengths, prefixes = exchange.variants(sources)
        self.assertEqual(lengths, [1, 0])
        self.assertEqual(prefixes["Base Next"], [[1], [3], [8], [], [], []])
        self.assertEqual(prefixes["Adapted Previous"], [[13], [10], [11], [], [], []])
        self.assertEqual(prefixes["Adapted Full"], sources["Adapted"])
        self.assertRaises(
            ValueError, exchange.variants, {"Base": [], "Adapted": [[], [], []]}
        )

    def test_exchange_uses_only_the_adapted_reader(self):
        cat = {
            f"2023-{i + 1:02d}": {"magnitude": 7.2 if i < 6 else 7.1, "id": str(i)}
            for i in range(12)
        }
        panels = exchange.ref.make_panels(cat, commands=True)
        prompts, answers = zip(
            *[(x, y) for p, t in panels.values() for x, y in zip(p, t, strict=True)],
            strict=True,
        )
        self.assertTrue(
            all(
                v[1]
                for v in exchange.classify([(x, 3, True) for x in answers], answers)
            )
        )

        class Client:
            def tokens(self, system, user):
                return [1, 17, 34, *phase.policy.END]

            def request(self, path, body, timeout):
                if path == "/detokenize":
                    return {"content": "invalid"}
                if body["n_predict"] == phase.CAP:
                    seq = [3, 35, 2] if body["lora"][0]["scale"] else [4, 5, 35, 2]
                else:
                    if not body["lora"][0]["scale"]:
                        raise AssertionError("Inactive command adapter")
                    seq = [8, 2]
                return [
                    {
                        "tokens": seq,
                        "stop_type": "eos",
                        "truncated": False,
                        "tokens_predicted": len(seq),
                        "index": i,
                        "generation_settings": {"lora": body["lora"]},
                    }
                    for i in range(len(body["prompt"]))
                ]

        runtime = SimpleNamespace(
            advice="extra", engine=SimpleNamespace(calls=[], client=Client(), slots=12)
        )
        with (
            patch.object(exchange, "trials", lambda: (prompts, answers)),
            patch.object(phase.g.e, "guidance", lambda: "extra"),
            patch.object(
                phase.g.e.pr, "cached", lambda: {"direct": {}, "deliberating": {}}
            ),
        ):
            data = asyncio.run(exchange.evaluate(runtime, "deliberating"))
        exchange.validate(data)
        self.assertEqual(data["lengths"], [1] * 24)
        self.assertEqual(sum(n for n, _, _ in runtime.engine.calls), 11 * 72)
        data["lengths"][0] = 2
        self.assertRaises(ValueError, exchange.validate, data)

    def test_paired_effects_keep_exhibits_together(self):
        scores = {k: {"minimal": set()} for k in phase.MODES}
        wins = {(name, "card", True) for name in phase.g.book.TOPICS}
        scores["Command"]["minimal"] = wins
        scores["Work"]["minimal"] = wins
        self.assertEqual(
            phase.conditional_effects(scores, "minimal"),
            ["+10.00", "-10.00", "+20.000", 12, "+20.000 to +20.000"],
        )

    def test_share_first_only_and_keep_charge(self):
        a, b = reader({}, False), reader({}, True)
        b.cache = a.cache
        prompts = [[34], [4, 34]]
        first = a.batch(prompts)
        self.assertEqual(first, [("OK", 10, True)] * 2)
        self.assertEqual(b.batch(prompts), first)
        self.assertEqual(b.reused, 2)
        self.assertEqual(b.long.history, [])
        self.assertEqual(a.direct.history, b.direct.history)
        self.assertEqual(b.direct.history[0], [34, 10, 11, 35, 6566, 1058])
        self.assertRaises(ValueError, b.batch, [[34]])
        b.actions.append([2, 20, 1])
        b.batch([[5, 34]])
        self.assertEqual(b.long.history, [[5, 34]])
        self.assertEqual(b.reused, 2)

    def test_limits(self):
        self.assertEqual(phase.prefix([8] * 48)[1], "limit")
        self.assertEqual(phase.prefix([8, 2]), ([8], "early"))
        self.assertRaises(ValueError, phase.prefix, [8])
        self.assertRaises(ValueError, phase.host.AdapterRequests, None, 1)
