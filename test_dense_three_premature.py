import unittest
from types import SimpleNamespace

import dense_three_premature_report as report

first, probe = report.first, report.probe


class Premature(unittest.TestCase):
    def test_no_overlap(self):
        self.assertEqual(len(set(first.selection())), 32)
        self.assertFalse(set(first.selection()) & set(first.prior.selection()))

    def test_constant_first(self):
        chosen = {
            "paired" + str(n): [[0, i] for i in range(11)] + [[1, 1]]
            for n in first.BUDGETS
        }
        plan = first.plans(chosen)
        self.assertEqual(len(plan[first.FIRST]), 11)
        self.assertEqual(plan["later26"], [[1, 1]])
        chosen["paired53"][0] = [0, 15]
        with self.assertRaises(ValueError):
            first.plans(chosen)

    def test_token_scores(self):
        x = [
            (probe.STOP, probe.STOP, 0.5, 3.0, 2.0, 1.0),
            (19, probe.YES, -1.0, 1.0, 3.0, 4.0),
        ]
        p = [((probe.STOP,), ""), ((probe.NO, probe.STOP), "NO")]
        self.assertEqual(report.rates(x, p), (1, 1, 1, 1, "-1.00", 1))
        with self.assertRaises(ValueError):
            report.rates(x, p[:1])

    def test_incomplete(self):
        qs = [SimpleNamespace(code="word", answer="YES")] * 4
        raw = [
            ((2,), ""),
            ((probe.YES, 2), "YES"),
            ((probe.NO, 2), "NO"),
            ((probe.YES,), "YES"),
        ]
        self.assertEqual(report.scores(qs, raw), ({1}, 2, 1))

    def test_scopes(self):
        src = probe.program()
        for text in (
            "j+channels<n",
            "j+channels==n",
            "layer<=6",
            "layer>6",
            "gpu=false",
        ):
            self.assertIn(text, src)
        self.assertIn("gpu=false", first.program())


class Reallocate(unittest.TestCase):
    def test_panel(self):
        move = report.move
        idx = move.selection()
        self.assertEqual(len(set(idx)), 96)
        self.assertFalse(set(idx) & set(first.selection() + first.prior.selection()))
        qs = move.data.questions()
        for code in ("word", "ab", "ba"):
            self.assertEqual(sum(qs[i].code == code for i in idx), 32)

    def test_shift(self):
        move = report.move
        sizes = move.fit.rank.SIZES
        ordered = [[i, j] for i, n in enumerate(sizes) for j in range(n // 2)][:106]
        other = [[i, sizes[i] - 1 - j] for i, j in ordered]
        source = {
            k + str(n): seq[:n]
            for n in (26, 53, 106)
            for k, seq in (("paired", ordered), ("random", other))
        }
        result = move.plans(source)
        for n in (26, 53):
            a, b = [result[k + str(n)] for k in ("spared", "shuffled")]
            self.assertEqual(len(a), n)
            self.assertFalse(any(i == 0 for i, j in a))
            self.assertEqual([i for i, _ in a], [i for i, _ in b])
            self.assertEqual(len(set(map(tuple, a)) - set(map(tuple, ordered[:n]))), 11)
        source["random106"][0] = [1, 1]
        with self.assertRaises(ValueError):
            move.plans(source)


class MatchedAnswers(unittest.TestCase):
    def test_decisive_input(self):
        m = report.move
        all_q = m.data.questions()
        qs = [all_q[i] for i in m.selection()]
        actual = [(q.answer, True) for q in qs]
        constant = [(m.data.s.CODES[q.code][0], True) for q in qs]
        side = [(m.data.s.CODES[q.code][q.direction], True) for q in qs]
        reverse = [
            (m.data.s.CODES[q.code][int(q.side == q.direction)], True) for q in qs
        ]
        self.assertEqual(report.paired(qs, actual), [48, 0, 0, 0, 48, 0, 0, 0, 24, 8])
        self.assertEqual(report.paired(qs, constant), [0, 0, 48, 0, 0, 0, 48, 0, 0, 0])
        self.assertEqual(report.paired(qs, side), [0, 0, 48, 0, 24, 24, 0, 0, 0, 0])
        self.assertEqual(report.paired(qs, reverse), [0, 48, 0, 0, 0, 48, 0, 0, 0, 0])
        actual[0] = (qs[0].answer, False)
        self.assertEqual(report.paired(qs, actual), [47, 0, 0, 1, 47, 0, 0, 1, 23, 7])
        with self.assertRaises(ValueError):
            report.paired(qs, actual[:-1])
        with self.assertRaises(ValueError):
            report.paired(qs[:-1] + qs[:1], actual)


class Exchange(unittest.TestCase):
    def test_swaps(self):
        swap = report.swap
        data = swap.move.data
        qs = [data.questions()[i] for i in swap.move.selection()]
        opposite = swap.opposite(qs)
        for i, j in enumerate(opposite):
            self.assertEqual(i, opposite[j])
            self.assertEqual(qs[i].code, qs[j].code)
            self.assertNotEqual(qs[i].side, qs[j].side)
        with self.assertRaises((ValueError, KeyError)):
            swap.opposite(qs[:-1])
        src = swap.program()
        self.assertIn("bridge.patch=use && step==0;", src)
        self.assertIn("if(b.patch) b.value=b.forced;", src)
        self.assertIn(
            'check(!b.patch,"External signal forbidden");',
            swap.prior.runner.program(swap.prior.runner.CPU),
        )
        self.assertEqual(swap.stage(swap.RESET).marker(swap.RESET), swap.READY)
