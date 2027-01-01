"""Deployment size, intervention pairing and blinded endpoint scoring."""

import math
from itertools import pairwise
from unittest import TestCase

import dense_three_boundary_cases as cases
import dense_three_gap_report as r

t = r.trial
cut = t.cut


class DeliveryTest(TestCase):
    def test_pilot_pairs(self):
        qs = cases.questions()
        sample = [qs[i] for i in t.subset(qs)]
        self.assertEqual(len(sample), 384)
        ids = {q.uid for q in sample}
        for q in sample:
            self.assertIn(q._replace(query=1 - q.query).uid, ids)
            for k in range(3):
                self.assertIn(q._replace(limit=k).uid, ids)
        self.assertEqual(t.subset(qs), t.subset([q._replace(answer="") for q in qs]))

    def test_counterfactuals(self):
        for x in (0, t.LIMIT, -t.LIMIT, 0.25, -1):
            for a in t.PATCH:
                self.assertEqual(t.intervention(a, x), x)
        for x in (1e-5, 0.062, -0.035):
            y = t.intervention(t.FLOOR, x)
            self.assertEqual(y, math.copysign(t.LIMIT, x))
            self.assertEqual(t.intervention(t.OPPOSITE, x), -y)
        self.assertRaises(ValueError, t.intervention, t.FLOOR, math.nan)
        self.assertRaises(ValueError, t.intervention, cut.FAR, 0.02)

    def test_heads(self):
        w = cut.gain.VECTOR
        raw = (
            w.pack(1, 2, 3, 4, *([0.25] * (len(w.unpack(bytes(w.size))) - 4)))
            + b"unchanged"
        )
        for gain in cut.SCALES.values():
            changed = cut.gain.scale(raw, gain)
            self.assertEqual(changed[w.size :], raw[w.size :])
            self.assertEqual(w.unpack_from(changed)[:4], (1, 2, 3, 4))
            self.assertEqual(set(w.unpack_from(changed)[4:]), {gain / 4})
        self.assertEqual(cut.head(cut.FULL), cut.head(cut.CUT))
        self.assertEqual(cut.head(cut.CUT_FAR), cut.head(cut.FAR))
        self.assertEqual(cut.head(cut.RESET), cut.head(cut.FULL))

    def test_last_block(self):
        for program in (t.runner.program(), r.evidence.program()):
            for phrase in (
                '"l_out-14"',
                '"ffn_swiglu-14"',
                '"ffn_swiglu-13"',
                "llama_model_n_layer(model) == 15",
            ):
                self.assertEqual(program.count(phrase), 1)
            self.assertNotIn('"ffn_swiglu-18"', program)
        for layer in range(19):
            old = f"blk.{layer}.ffn_down.weight"
            new = cut.packing.renumber(old, cut.DROP)
            if layer in cut.DROP:
                self.assertIsNone(new)
            else:
                self.assertEqual(new, old if layer <= 13 else "blk.14.ffn_down.weight")
        for arm in r.evidence.ORDER:
            session = r.evidence.stage(arm in cut.SHORT)
            dispatch = session.Engine.generate.__globals__
            self.assertEqual(
                dispatch["binary"](11 if arm in cut.SHORT else 7),
                r.evidence.binary(arm),
            )
            self.assertEqual(dispatch["b"].vector(arm), cut.head(arm))

    def test_scores(self):
        q = next(q for q in cases.questions() if q.code == "word" and q.answer == "YES")
        qs = [q] * 4
        yes, no = r.LABELS["YES"], r.LABELS["NO"]
        rec = [
            ((yes, 2), "YES"),
            ((no, 2), "NO"),
            ((yes, yes, 2), "YES YES"),
            ((yes, 2), "YES"),
        ]
        h = [0.01, 0.02, 0.03, -0.04]
        self.assertIn((q.kind, "weak", 4, 1, 3, 1, 1, 1, 2), list(r.stages(qs, rec, h)))
        self.assertIn(
            (q.kind, "weak", 1, 1, 1, 0, 0, 0, 1),
            list(r.stages([q], [((17, yes, 2), " YES")], [0.01])),
        )
        self.assertRaises(ValueError, list, r.stages(qs, rec, h[1:]))
        qs = cases.questions()
        qs = [qs[i] for i in t.subset(qs)]
        gold = [q.answer for q in qs]
        signals = [0.01 if a in ("A", "YES") else -0.01 for a in gold]
        empty = [""] * len(qs)
        rows = r.compare(qs, signals, {cut.FULL: gold, cut.CUT: empty}, gold)
        self.assertIn("| inventory | short | 192 | 0 | 192 | 0 | 192 |", rows)
        self.assertIn("| parcel | thought | 192 | 192 | 0 | 0 | 0 |", rows)

    def test_order(self):
        for p in t.PANELS:
            jobs = list(t.jobs(p))
            self.assertIn(t.source(p), jobs[0].requires)
            self.assertEqual(jobs[-1].marker, t.marker(p, cut.RESET))
            for first, second in pairwise(jobs):
                self.assertIn(first.marker, second.requires)
        jobs = list(r.evidence.jobs())
        self.assertIn(t.marker(t.PILOT, cut.RESET), jobs[1].requires)
        self.assertEqual(jobs[-1].marker, r.evidence.marker(cut.RESET))
