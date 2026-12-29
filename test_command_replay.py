"""Validate frozen prefixes, argument independence and continuation scoring."""

import unittest

import command_replay as m


class Continuations(unittest.TestCase):
    def test_parser_never_chooses_month(self):
        one, two = list(dict.fromkeys(m.g.book.MONTHS.values()))[:2]
        for value in (one, two):
            for text in ("WEB" + value, "WEB " + value + " " + two):
                self.assertEqual(m.normalize(text, True), "WEB " + value)
                self.assertEqual(m.normalize(text, False), text)
        for text in (
            "WEB 2100-14 more",
            "WEB",
            "WEB " + one,
            "WEB nonsense " + one,
            "FACTS " + one + " more",
            "WEB" + one + " more",
        ):
            self.assertEqual(m.normalize(text, True), text)

    def test_first_turn_does_not_touch_subsequent_calls(self):
        from unittest.mock import patch

        with (
            patch.object(m, "read", return_value={}),
            patch.object(m.g, "render", return_value="p"),
        ):
            self.verify(["p"] * 144)

    def verify(self, inputs):
        from unittest.mock import Mock

        engine = Mock()
        first = [("", 24, False)] * len(inputs)
        replay = m.FirstTurn(engine, first)
        self.assertRaises(ValueError, replay.generate, inputs[:-1], 24)
        self.assertEqual(replay.generate(inputs, 24), first)
        engine.generate.assert_not_called()
        replay.generate(inputs[:2], 24)
        engine.generate.assert_called_once_with(inputs[:2], 24)

    def test_jobs_require_deployed_actions(self):
        import campaign

        plan = list(campaign.plan())
        for k, j in zip(m.FILES, m.jobs(), strict=True):
            self.assertEqual(plan.count(j), 1)
            self.assertIn(m.c.marker(k), j.requires)
            self.assertIn(m.g.marker(k, m.MODE), j.requires)
            self.assertIn(m.g.marker(m.BASE, m.MODE), j.requires)

    def test_distinguish_recovered_success_from_drift(self):
        from unittest.mock import patch

        month = next(iter(m.g.book.MONTHS.values()))
        key = ("a", "card", True)
        panel = [{"uid": "u", "name": "a", "condition": "card", "above": True}]
        traces = [{"uid": "u", "text": "WEB" + month, "tokens": [1, 2], "done": True}]
        data = {
            "strict": [{"actions": [["invalid", "", 2]]}],
            "syntax": [{"actions": [["web", month, 2]]}],
        }
        old = {"minimal": {"b"}, "reading": {"r"}}
        new = {"minimal": {key, "c"}, "reading": {"s"}, "pairs": set()}
        with (
            patch.object(m.g, "panel", return_value=panel),
            patch.object(m.g, "score", side_effect=[old, new, old]),
        ):
            self.assertEqual(
                m.results(traces, data, old, {key, "b"}),
                [1, 0, 1, 1, 1, 1, 2, 2, 0, 1, 1, 1, 2],
            )
            data["strict"][0]["actions"][0][2] = 3
            self.assertRaises(ValueError, m.results, traces, data, old, {key})
