"""Validate task selection, independent outcomes and projection controls."""

import unittest
from unittest.mock import patch

import torch

import campaign
import choice_response as x
import rule_choice as c
import rule_choice_report as report
from skills_probe import Case, digest


def fake_panel():
    return tuple(
        Case(f"{mode}-{i}-{j}", domain, "text", "YES")
        for mode in c.FORMATS
        for i in range(48)
        for j, domain in enumerate(
            (("card", "reading")[i % 2], ("logic", "riddle")[(i // 4) % 2])
        )
    ), ()


class Choice(unittest.TestCase):
    def test_identical_inputs_except_selector(self):
        items = (("card", "record", "a"), ("logic", "puzzle", "b"))
        for mode, letters in (("record", "AB"), ("puzzle", "BA")):
            (a, first), (z, last) = [
                c.combine(items, mode, which) for which in range(2)
            ]
            self.assertEqual(a, z)
            self.assertEqual(first[:-2], last[:-2])
            self.assertEqual(first[-2] + last[-2], letters)
        self.assertEqual(c.combine(items, "native", 1), (c.live.DIRECT, "puzzle"))
        self.assertEqual(c.combine(items, "common", 0), (c.SYSTEM, "record"))

    def test_single_token(self):
        req = tuple(range(384))
        for tail in ([0, 1], [1, 1], [0, 0]):
            ids = [[0, 0], tail] * 192
            with (
                patch.object(c, "panel", return_value=([], req)),
                patch.object(c, "TOKENS", digest((req, ids))),
                patch.object(c.b.p.web, "TOKENS", ("x", digest(ids[:96:2]))),
            ):
                if tail == [0, 1]:
                    self.assertEqual(len(c.validate_ids(ids)), 384)
                else:
                    self.assertRaises(ValueError, c.validate_ids, ids)

    def test_readout_requires_exact_case(self):
        qs = [Case("1", "card", "prompt", "WEB test")]
        data = {"rows": [{"pred": "web test", "done": True}]}
        with (
            patch.object(c, "panel", return_value=(qs, ())),
            patch.object(c.direct, "validate"),
        ):
            self.assertFalse(c.check(data, {}))
            data["rows"][0]["pred"] = "WEB test"
            self.assertEqual(c.check(data, {}), {"1"})
        self.assertRaises(
            ValueError,
            c.direct.collect,
            "teacher",
            None,
            qs,
            1,
            requests=[("sys", "wrong")],
        )

    def test_orthogonal_error_and_direction(self):
        def pair(v):
            return [(torch.ones(1, 1), torch.tensor([v]).T)]

        states = [torch.ones(4, 1)]
        y = x.measure(
            states,
            [pair([1, 0]), pair([0, 0])],
            {"f": pair([0.5, 2]), "z": pair([1, 0])},
        )
        self.assertEqual(y["f"], [[0.5, 4.25]] * 4)
        self.assertEqual(y["z"], [[1, 0], [1, 1]] * 2)
        self.assertRaises(ValueError, x.measure, states, [pair([1, 0])] * 2, {})

    def test_grouping_requires_same_answers_both_orders(self):
        groups = fake_panel()
        with patch.object(c, "panel", return_value=groups):
            hits = {q.uid for q in groups[0]}
            complete = report.outcomes(hits)
            self.assertEqual([len(s) for s in complete[-1][0]], [24] * 4)
            self.assertEqual(len(complete[-1][1]), 48)
            hits -= {"record-0-0", "puzzle-1-1", "common-3-0"}
            self.assertEqual(report.outcomes(hits)[-1][1], set(range(2, 48)))

    def test_formats_are_only_a_diagnostic(self):
        cases, _ = fake_panel()
        outputs = {
            "logic": "Ben",
            "riddle": "abc",
            "card": "NO 123 4",
            "reading": "NO 123 4",
        }
        replies = [{"done": True, "pred": outputs[q.domain]} for q in cases]
        replies[192]["done"] = False
        replies[291]["pred"] = "Unknown"
        replies[201]["pred"] = "ABC"
        with (
            patch.object(c, "panel", return_value=(cases, ())),
            patch("rule_names.roles", return_value=["Ben"]),
        ):
            self.assertEqual(
                report.formats({"rows": replies})[-1][1],
                set(range(48)) - {0, 1, 4},
            )

    def test_distinguish_gap_from_error(self):
        rows = [[1, 0], [0, 0]] * 192
        with patch.object(c, "panel", return_value=fake_panel()):
            data = {k: rows for k in c.r.BLEND}
            x.validate(data)
            scores, diff = list(report.contrasts(rows))[-1]
            self.assertEqual(scores, [1, 0, 0, 0])
            self.assertEqual(diff, [1] * 12)
            rows[0] = [0, 0]
            self.assertRaises(ValueError, x.validate, data)

    def test_campaign(self):
        tasks = list(campaign.plan())
        jobs = list(c.jobs())
        self.assertEqual(len(jobs), len(c.FILES) + 1)
        for t in jobs + [x.job()]:
            self.assertEqual(tasks.count(t), 1)
            for dep in t.requires:
                for parent in tasks:
                    if parent.marker == dep:
                        self.assertLess(tasks.index(parent), tasks.index(t))
        self.assertIn(c.INPUTS, x.job().requires)
        self.assertNotIn(c.marker("teacher"), x.job().requires)
