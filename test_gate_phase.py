"""The command stage cannot select its own prefix or reuse another work condition."""

import unittest
from collections import Counter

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
