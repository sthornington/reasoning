import unittest
from collections import Counter
from itertools import product

import campaign
import dense_three_digit_shift_report as r

d, t = r.data, r.study


class DigitShift(unittest.TestCase):
    def test_offsets_and_truth(self):
        self.assertEqual(len(d.questions()), 3072)
        values = Counter()
        for k in tuple(d.keys()):
            for p in d.PANELS:
                (left, right), cut = d.values(k, p)
                q = d.question(k, p)
                self.assertEqual(q.side, int((left, right)[k.query] >= cut))
                self.assertEqual(q.answer, d.s.CODES[k.code][int(k.rule != q.side)])
                actual = (left, right)[k.query]
                cue = actual % 10 > 5
                values[k.task, p] += int(cue != q.side)
                if k.task == d.INVENTORY:
                    w = d.worlds()[k.task, k.scenario]
                    removed = cut - w.quota
                    self.assertTrue(0 < removed < min(left, right))
                    self.assertIn(f"removed {removed} parts", q.prompt)
                    self.assertIn(f"{w.quota} parts left", q.prompt)
                else:
                    self.assertIn(f"{cut} kg?", q.prompt)
        for task in d.TASKS:
            self.assertEqual(values[task, d.INSIDE], 192)
            self.assertEqual(values[task, d.ACROSS], 576)
        with self.assertRaises(ValueError):
            d.section("other")

    def test_pair_partition(self):
        for unit, k, v in r.comparisons()[0]:
            self.assertEqual(sum(i != j for i, j in zip(k, v, strict=True)), 1)
            self.assertEqual(
                d.predicate(k) != d.predicate(v), unit in ("amount", "boundary")
            )
            if unit == "amount":
                self.assertTrue(d.predicate(v))
            if unit == "boundary":
                self.assertFalse(d.predicate(v))
        panels = {}
        for p in d.PANELS:
            qs = d.questions()[d.section(p)]
            gold = [[q.uid, q.answer, 1, True, None] for q in qs]
            scores, answers = r.measure(p, gold)
            panels[p] = scores, answers
            self.assertEqual(
                [len(scores[u]) for u in r.UNITS], [1536, 384, 384, 768, 768, 192]
            )
            with self.assertRaises(ValueError):
                r.measure(p, gold[::-1])
        ref = r.combined(panels)
        rows, flips = [], []
        r.append(rows, flips, "a", "b", panels, ref)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(flips), 2)
        for task in d.TASKS:
            a, b = [panels[p][1] for p in d.PANELS]
            self.assertEqual(r.changes(a, b, task), [768, 0, 0, 0, 0])

    def test_pure_shortcut(self):
        cue = {}
        for p in d.PANELS:

            def guess(k, p=p):
                high = d.values(k, p)[0][k.query] % 10 > 5
                return d.s.CODES[k.code][int(k.rule != high)]

            seq = [
                [d.question(k, p).uid, guess(k), 1, True, None] for k in tuple(d.keys())
            ]
            cue[p] = r.measure(p, seq)
            self.assertEqual(len(cue[p][0]["boundary"]), 0)
            self.assertEqual(len(cue[p][0]["sets"]), 0)
        for task in d.TASKS:
            x, y = [cue[p][1] for p in d.PANELS]
            self.assertEqual(r.changes(x, y, task), [0, 0, 768, 0, 0])
            self.assertEqual(r.changes(y, x, task), [0, 0, 0, 768, 0])
            self.assertEqual(r.changes(x, dict.fromkeys(y, 0), task), [0, 0, 0, 0, 768])
        self.assertFalse(r.combined(cue)[r.BOTH]["answer"])

    def test_frozen_schedules(self):
        jobs = [*d.jobs(), *t.jobs()]
        self.assertEqual(len(jobs), 34)
        self.assertEqual(len({j.key for j in jobs}), 34)
        self.assertEqual(len({j.marker for j in jobs}), 34)
        for j in jobs[2:]:
            p, c, a = j.command[-3:]
            self.assertIn(r.fit.marker(c), j.requires)
            self.assertIn(d.DEST, j.requires)
            self.assertEqual(j.marker, r.trial.marker(p, c, a))
            self.assertEqual(
                r.trial.stage(p, c).runner.EXE, t.runner.native(t.runner.LOGIC).EXE
            )
            self.assertEqual(
                r.trial.stage(p, c).fit.head(a), t.previous.engine(c).fit.head(a)
            )
        z = t.previous
        for p in (z.trial.TOOLS, z.trial.REPLAY):
            old = list(z.transfer(p))
            new = list(campaign.selector_transfer(z, p))
            self.assertEqual(len(new), 16)
            for before, after in zip(old, new, strict=True):
                self.assertEqual(before.key, after.key)
                self.assertEqual(before.marker, after.marker)
                self.assertEqual(before.command, after.command)
                _, c, _ = after.command[-3:]
                self.assertIn(z.trial.prior.marker(p, c, z.fit.RESET), after.requires)
                self.assertIn(
                    z.trial.marker(z.trial.WORDS[1], c, z.fit.RESET), after.requires
                )
                self.assertNotIn(
                    z.fresh.marker(z.exam.NEW, c, z.fit.RESET), after.requires
                )
        for c, p in product(z.fit.CUTS, d.PANELS):
            self.assertIn(r.trial.marker(p, c, z.fit.RESET), set(r.milestones()))


if __name__ == "__main__":
    unittest.main()
