import itertools
import struct
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import dense_three_receipt_decision_report as decisions
import dense_three_receipt_report as r

h, f, z = r.h, r.fit, r.z
cap = f.cap


class ReceiptTests(TestCase):
    def test_no_target_in_runner(self):
        src = h.program(h.RUNNER.TOOLS)
        self.assertIn("bridge.locate(pos+2)", src)
        self.assertIn("bridge.locate(pos)", src)
        self.assertIn("bridge.source()==slot", src)
        self.assertNotIn("std::cin>>target", src)
        self.assertNotIn("treatment", h.RUNNER.program(h.RUNNER.TOOLS))
        src = cap.program(cap.RUNNER.TOOLS)
        self.assertIn("bridge.contacts()", src)
        self.assertNotIn("reply.push_back", src)
        for module in (h, cap):
            self.assertRaises(ValueError, module.program, h.RUNNER.LOGIC)

    def test_receipt_address(self):
        keys = ["2020-03", "2001-11", "2012-02"]
        x = [19267, 4061, 0, 19267, 4061, 7, 8] + [
            t for key in keys for t in h.key_ids(key)
        ]
        self.assertEqual(h.position(x), 3)
        self.assertEqual(h.dates(x), [7, 14, 21])
        self.assertEqual(cap.target(x, keys, 2), (21, 7))
        self.assertRaises(ValueError, cap.target, x + h.key_ids(keys[1]), keys, 0)
        self.assertRaises(ValueError, cap.target, x, keys[::-1], 0)
        self.assertRaises(ValueError, h.position, x[3:])
        self.assertRaises(ValueError, h.key_ids, "202002")
        before = ((14089, 2), "NO")
        after = ((1488, 2), "WEB")
        ev = (3, 7, 21, 10, 21, 11, 7, 2, 14089, 14089, 21, 1, 1488, 0, len(x), 0.8)
        h.validate(x, before, after, ev, h.MASK)
        for idx, val in (
            (0, 0),
            (6, 8),
            (10, 14),
            (12, 2),
            (14, 1),
            (15, float("nan")),
        ):
            with self.assertRaises(ValueError):
                h.validate(x, before, after, ev[:idx] + (val,) + ev[idx + 1 :], h.MASK)
        self.assertRaises(ValueError, h.validate, x, before, after, ev, h.SHAM)

    def test_only_64_weights(self):
        before = bytes(870288)
        block = struct.pack("<64f", *range(1, 65))
        after = f.replace(before, block)
        self.assertEqual(len(after), len(before))
        self.assertEqual(after[867436:867692], block)
        self.assertEqual(f.replace(after, bytes(256)), before)
        for bad in (block[:-1], struct.pack("<f", float("inf")) + block[4:]):
            self.assertRaises(ValueError, f.replace, before, bad)

    def test_paired_scores(self):
        gold = np.ones(216)
        guess = gold.copy()
        guess[:2] = 0
        guess[3] = 0
        history = np.arange(216) % 2
        place = np.repeat(np.arange(3), 72)
        self.assertEqual(
            f.scores(guess, gold, place, history), [107, 106, 106, 34, 36, 36]
        )
        self.assertRaises(ValueError, f.scores, guess, gold, place, 1 - history)

    def test_position_balance(self):
        pool = [["Subject" + str(j) + "x" * i for i in range(3)] for j in range(36)]
        cases = cap.examples(pool)
        self.assertEqual(len(cases), 648)
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(a[3:], b[3:])
            self.assertEqual(
                bytes(b[0]).replace(("Action FACT " + a[5] + "\n").encode(), b""),
                bytes(a[0]),
            )
        for section in (cases[: cap.TRAIN], cases[cap.TRAIN :]):
            for i in range(3):
                self.assertEqual(sum(x[3] == i for x in section), len(section) // 3)

    def test_pair_scorer_requires_reversal(self):
        qs = [
            {"need": "both", "name": str(i), "condition": "normal", "above": b}
            for i in range(24)
            for b in (True, False)
        ]
        b = SimpleNamespace(
            panel=lambda: qs, e=SimpleNamespace(target=lambda q, c: q["above"])
        )
        s = SimpleNamespace(
            PANELS=[("a", b), ("b", b)], g=h.parent.stage.stage(h.parent.TOOLS).s.g
        )
        needs = {
            (p, (q["name"], q["condition"], q["above"])): "both"
            for p in ("Search A", "Search B")
            for q in qs
        }
        ev = {"minimal": set(list(needs)[:3]), "sufficient": set(needs)}
        with patch.object(r, "read", return_value={}):
            self.assertEqual(
                r.reversals(SimpleNamespace(s=s), needs, ev)[0],
                ("Search A", 48, 24, 3, 1, 2),
            )
            b.e.target = lambda q, c: True
            self.assertRaises(ValueError, r.reversals, SimpleNamespace(s=s), needs, ev)

    def test_schedule(self):
        jobs = [
            *h.jobs(),
            *cap.jobs(),
            f.job(),
            *(j for p in z.PANELS for j in z.jobs(p)),
        ]
        self.assertEqual(len(jobs), 17)
        self.assertEqual(
            list(decisions.d.jobs())[1].requires[1], z.marker(z.TOOLS, f.RECEIPT)
        )
        for p in z.PANELS:
            series = list(z.jobs(p))
            for j, k in itertools.pairwise(series):
                self.assertIn(j.marker, k.requires)
            self.assertEqual(series[-1].marker, z.marker(p, f.RESET))
        with patch.object(
            z,
            "marker",
            side_effect=lambda p, a: SimpleNamespace(is_file=lambda: a == f.PAIRED),
        ):
            self.assertRaises(ValueError, r.available, z.TOOLS)

    def test_first_token_only(self):
        d = decisions.d
        x = [1054, 1046, 1048, 13, 1055, 1046, 1048]
        before = ((d.YES, 2), "YES")
        after = ((d.NO, 2), "NO")
        ev = (
            0,
            4,
            0,
            4,
            7,
            77,
            d.YES,
            2,
            1,
            1,
            0,
            4,
            d.NO,
            0.8,
            1.5,
            1.5,
            1.0,
            1.0,
            1.0,
            1.0,
        )
        d.validate(x, before, after, ev, d.MINUS)
        self.assertRaises(ValueError, d.validate, x, before, after, ev, d.PLUS)
        self.assertRaises(
            ValueError,
            d.validate,
            x,
            before,
            ((d.YES, 77, 2), "YES X"),
            ev[:12] + (d.YES,) + ev[13:],
            d.PLUS,
        )
        self.assertEqual(d.decimals(x), [0, 4])
        self.assertIn(
            "bridge.question=bridge.observation=-1", d.program(d.RUNNER.TOOLS)
        )

    def test_pairs_are_opposites(self):
        q = {
            "name": "X",
            "condition": "need",
            "above": True,
            "threshold": 7.2,
            "card": "X",
            "month": "2000-01",
        }
        first = ("A", q, "YES", None)
        other = ("A", dict(q, above=False), "NO", None)
        self.assertEqual(decisions.pairs([first, other]), [(0, 1)])
        self.assertRaises(ValueError, decisions.pairs, [first, first])
        self.assertEqual(decisions.matched([True, False], [(0, 1)]), 0)
