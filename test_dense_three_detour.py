import unittest
from itertools import product
from types import SimpleNamespace

import dense_three_detour_report as r

t = r.trial
d = t.data


class RouteChanges(unittest.TestCase):
    def test_degrees_and_switch(self):
        records = list(d.worlds())
        self.assertEqual(len(records), 32)
        for kind, _, pair, indices in records:
            self.assertEqual(sorted(indices), list(range(4 if kind == d.SHORT else 12)))
            for names in pair:
                a, b = names[0], names[3]
                off, on = (d.graph(kind, names, j) for j in (0, 1))
                self.assertTrue(d.solve(on, a, b))
                self.assertFalse(d.solve(off, a, b))
                self.assertEqual(d.degrees(on) == d.degrees(off), kind == d.MIDDLE)
                if kind == d.MIDDLE:
                    self.assertEqual(
                        {e for e in on if a in e or b in e},
                        {e for e in off if a in e or b in e},
                    )
                    self.assertEqual(len(set(on) - set(off)), 2)
        with self.assertRaises(ValueError):
            d.graph("unknown", tuple(range(8)), True)

    def test_matched_design(self):
        qs = d.questions()
        self.assertEqual(len(qs), 3072)
        self.assertEqual(len({q.uid for q in qs}), 3072)
        self.assertFalse(
            {q.prompt for q in qs} & {q.prompt for q in d.earlier.questions()}
        )
        both = []
        for p in d.PANELS:
            sub = qs[d.section(p)]
            self.assertEqual(len(sub), 1536)
            hits, _ = r.cross.measure(
                sub, [[q.uid, q.answer, 1, True, None] for q in sub]
            )
            both.append(hits)
        self.assertEqual(*both)
        self.assertEqual(
            [len(both[0][u]) for u in r.fit.UNITS], [1536, 768, 768, 384, 128]
        )
        self.assertTrue(
            r.overlap(r.BOTH, {r.fit.BASE: both[0]}, {"direct": {r.BOTH: both[0]}})
        )

    def test_endpoint_shortcuts(self):
        qs = d.questions()[d.section(d.FLIGHT)]
        for kind in d.KINDS:
            group = [q for q in qs if q.kind == kind]
            self.assertEqual(len(group), 384)
            # Read only the edges entering the named destination.
            correct = 0
            for q in group:
                facts, ask = q.prompt.split(". Is it ")
                to = ask.split(" to ")[-1].split()[0]
                incoming = any(
                    item.strip().endswith(" to " + to) for item in facts.split(",")
                )
                correct += incoming == bool(q.side)
            self.assertEqual(correct, 384 if kind in (d.END, d.SHORT) else 192)

    def test_signal(self):
        index = d.pairs(d.questions()[d.section(d.FLIGHT)])
        h = [None] * len(index)
        for (_, _, x, y, q, rule, code), i in index.items():
            h[i] = (2 * (x, y)[q] - 1) * (2 * rule - 1) * (-1 if code == "ba" else 1)
        for k in d.KINDS:
            self.assertEqual(r.contrasts(index, h, k), (2.0, 0.0, 192))
        signals = {
            r.fit.BASE: [0.0] * len(h),
            r.f.COMMON: h,
            r.f.REVERSE: [-v for v in h],
        }
        z = SimpleNamespace(checked=lambda p, a: (None, signals[a]))
        self.assertEqual(len(r.trace(z, d.FLIGHT, index, d.KINDS)), 12)
        signals[r.f.REVERSE][0] = 0
        with self.assertRaises(ValueError):
            r.trace(z, d.FLIGHT, index, d.KINDS)

    def test_execution(self):
        work = [*d.jobs(), *t.trials(), t.long_job()]
        self.assertEqual(len(work), 39)
        self.assertEqual(len({job.marker for job in work}), 39)
        self.assertEqual(set(work[-1].requires), {*t.frozen(), d.READY, d.DEST})
        for p, c in product(d.PANELS, t.fit.CUTS):
            z = t.stage(p, c)
            self.assertEqual(z.gain.BASE, t.BASE)
            self.assertEqual(z.gain.RESET, t.RESET)
            self.assertEqual(z.fit.head(t.f.COMMON), r.fit.head(c, t.f.COMMON))
            self.assertEqual(z.fit.head(t.RAW), t.prior.head(c, t.RAW))
            self.assertEqual(z.fit.head(t.BASE), z.fit.head(t.RESET))


if __name__ == "__main__":
    unittest.main()
