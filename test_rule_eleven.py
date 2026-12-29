"""Synthetic controls for scoring, deployment order and prompt segmentation."""

from typing import ClassVar
from unittest import TestCase

import rule_eleven_prompt as p
import rule_eleven_report as report
import rule_eleven_time as t
import rule_substeps as s


class SubstepsTests(TestCase):
    attention: ClassVar = {
        "offset1": [11],
        "offset2": [6, 11],
        "offset4": [8, 13, 17, 19],
        "offset8": [7, 8, 9, 10, 13, 19, 21, 23],
    }

    def test_renumber(self):
        pair = [[11], [10]]
        for suffix in ("attn_output", "attn_norm"):
            self.assertIsNone(s.rename(f"blk.11.{suffix}.weight", pair))
            self.assertEqual(
                s.rename(f"blk.10.{suffix}.weight", pair), f"blk.10.{suffix}.weight"
            )
        for suffix in ("ffn_gate", "ffn_norm", "ffn_down", "ffn_up"):
            self.assertIsNone(s.rename(f"blk.10.{suffix}.weight", pair))
            self.assertEqual(
                s.rename(f"blk.11.{suffix}.weight", pair), f"blk.10.{suffix}.weight"
            )
        self.assertEqual(s.rename("token_embd.weight", pair), "token_embd.weight")
        self.assertRaises(ValueError, s.rename, "blk.11.other.weight", pair)

    def test_order(self):
        for k, n in zip(s.ARMS, (2, 2, 16, 32), strict=True):
            choices = s.candidates(k, self.attention[k])
            self.assertEqual(len(choices), n)
            self.assertEqual(len(set(map(s.mask, choices))), n)
            for layout in choices:
                names = [
                    s.rename(f"blk.{i}.{branch}_norm.weight", layout)
                    for i in range(26)
                    for branch in ("attn", "ffn")
                ]
                self.assertEqual(
                    [x for x in names if x],
                    [
                        f"blk.{i}.{branch}_norm.weight"
                        for i in range(26 - s.ARMS[k])
                        for branch in ("attn", "ffn")
                    ],
                )
        for bad in [
            ([11], [9]),
            ([10], [11]),
            ([11], []),
            ([6, 6], [5, 6]),
            ([14], [13]),
            ([15], [14]),
            ([25], [24]),
            ([7, 6], [6, 7]),
        ]:
            self.assertRaises(ValueError, s.mask, bad)

    def test_check_cannot_select(self):
        groups = [[(k,) for k in s.j.f.base.KINDS] for _ in range(2)]

        def run(multiplier):
            order = []

            def measure(part, layout):
                order.append(part)
                kl = sum(layout[1]) / 100
                if part:
                    kl = 5 + multiplier * kl
                return [[0, kl] for _ in groups[part]]

            winner = s.experiment({"attention": self.attention}, groups, measure)[
                "winners"
            ]
            self.assertEqual(order, [0] * 52 + [1] * 8)
            for att, ff in winner.values():
                self.assertNotEqual(att, ff)
            return winner

        self.assertEqual(run(1), run(-1))


class ElevenTests(TestCase):
    def test_files(self):
        self.assertEqual(
            t.e.names("omit6-joint11"),
            ["blk.10.attn_output.weight", "blk.10.ffn_down.weight"],
        )
        self.assertEqual(t.e.names("repeat-feed11"), ["blk.11.ffn_down.weight"])
        first = {
            "first": {"rows": [{"uid": 1, "answer": 0}]},
            "second": {"rows": [{"uid": 2, "answer": 1}]},
        }
        second = {
            "first": {"rows": [{"uid": 1, "answer": 2}]},
            "second": first["second"],
        }
        self.assertEqual(report.differences(first, second), [1, 0])
        second["first"]["rows"][0]["uid"] = 2
        self.assertRaises(ValueError, report.differences, first, second)

    def test_timing(self):
        sample = "1 1 2 3 4\n"
        rows = sample * t.COUNT
        text = rows + "".join(rows * 5 + f"RESTORED {i}\n" for i in range(2))
        text += "PHYSICAL 0 96 96 0\nPHYSICAL 1 95 96 0.1\n"
        t.parse(text)
        for bad in (
            text + "1\n",
            text.replace("RESTORED 1", ""),
            text.replace("0.1", "0"),
            text.replace("1 1 2", "1 nan 2", 1),
        ):
            self.assertRaises(ValueError, t.parse, bad)

    def test_signed_exchange(self):
        labels = [0, 0, 1, 3] * 24
        rows = [[0, 0, 0, 0, 0] for _ in labels]
        arms = {k: [v.copy() for v in rows] for k in ("exchange", "threshold")}
        for i in range(0, 96, 4):
            arms["exchange"][i][1] = 2
            arms["exchange"][i + 1][1] = -2
            arms["threshold"][i + 3][1] = 1
            arms["threshold"][i][1] = -1
        for off in (0, 48):
            self.assertEqual(t.exchange(arms, rows, labels, off, 0), [2, 1, 2, 1])
        self.assertEqual(
            t.counts([[t.TOKENS[i]] for i in (0, 0, 0, 2)], [0, 1, 2, 2]), (2, 1, 2)
        )
        self.assertRaises(ValueError, t.counts, rows, labels[:-1])

    def test_segments(self):
        header, body = p.message("α", "b\nc\nd\ne\nf").split(b"\n", 1)
        ends = list(map(int, header.split()))
        self.assertEqual(ends[-1], len(body))
        self.assertEqual(body[ends[1] : ends[2]], b"\nc\nd")
        self.assertRaises(ValueError, p.message, "bad", "too\nshort")
        text = ("5 8 12 16 20 23\n" + "7 1 2 3 4\n" * 16) * t.COUNT
        self.assertRaises(ValueError, p.parse, text)
        data = p.parse(text + "RESTORED\n")
        ref = {"base": data["base"], "feed": {"all": data["all"]}}
        p.validate(data, ref)
        data["edges"][0][2] = 2
        self.assertRaises(ValueError, p.validate, data, ref)
        data["edges"][0][2] = 5
        self.assertRaises(ValueError, p.validate, data, {**ref, "base": []})
