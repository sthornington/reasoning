import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_finish_report as r

p, u, a, e = r.p, r.u, r.a, r.e


def synthetic(x):
    return [[z, z - 1, -10, 0, 0, 100] for z in x]


class MatchedDecisions(unittest.TestCase):
    def test_panel(self):
        seen = set()
        for s in u.SPLITS:
            data = u.rows(s)
            self.assertEqual(len(data), 48)
            for start in range(0, 48, 8):
                family = data[start : start + 8]
                for j, z in enumerate(family):
                    self.assertNotIn(z["user"], seen)
                    seen.add(z["user"])
                    self.assertEqual(z["gold"] == "WEB", j % 4 in (1, 2))
                    if j % 4 in (0, 3):
                        self.assertNotEqual(family[j ^ 4]["gold"], z["gold"])
                    if j % 2 == 0:
                        x, y = (family[i]["user"].splitlines() for i in (j, j + 1))
                        self.assertEqual(x[:-2] + x[-1:], y[:-2] + y[-1:])
                        self.assertNotEqual(x[-2], y[-2])

    def test_cancellation(self):
        # Additive preference for either month or supplied record cancels.
        base = [11, 13, 18, 20] * 12
        added = [x + 3 * (i % 4 in (0, 3)) for i, x in enumerate(base)]
        self.assertEqual(p.contrasts(synthetic(base)), [0] * 6)
        self.assertEqual(p.contrasts(synthetic(added)), [3] * 6)
        x, y = r.margins(synthetic(base))
        self.assertEqual(x, y)
        self.assertEqual(r.margins(synthetic(added)), (x + 3, y))
        self.assertEqual(r.interval([3] * 6), (3, 3))
        lo, hi = r.interval([-2, -1, 0, 0, 1, 2])
        self.assertAlmostEqual(lo, -hi)
        self.assertLess(lo, 0)

    def test_selection(self):
        effects = {k: [0] * 6 for k in p.SITES}
        effects[7] = [2] * 6
        effects[20] = [-3] * 6
        self.assertEqual(p.select(effects), (7, 0, 20))
        self.assertEqual(sum(p.single(k) for k in p.SITES), p.ALL)
        effects.pop(0)
        with self.assertRaises(ValueError):
            p.select(effects)

    def test_actions(self):
        for s in u.SPLITS:
            scores = []
            for z in u.rows(s):
                word = z["gold"]
                scores.append(
                    [int(x == word) for x in ("YES", "NO", "FACT", "WEB")]
                    + [p.n.TOKENS[word], 1]
                )
            self.assertEqual(r.performance(scores, s), (24, 24, 24, 48, 6))
            scores[0][-2:] = [50, 3]
            self.assertEqual(r.performance(scores, s), (23, 23, 24, 47, 5))
            scores[1][-1] = 0
            with self.assertRaises(ValueError):
                p.validate(scores)

    def test_partition(self):
        self.assertEqual(
            r.prior.conservation({1, 2, 3, 4, 5}, {1, 2, 3}, {1, 4}, {1, 2, 5, 6}),
            ["1/1", "1/2", "0/1", "1/1"],
        )
        self.assertEqual(
            r.prior.conservation({1}, {1}, {1}, set()), ["0/1", "–", "–", "–"]
        )

    def test_sampler_uses_same_layer_bits(self):
        src = p.source()
        self.assertIn("(1 << tap.step)", src)
        self.assertLess(src.index("(1 << tap.step)"), src.index("tap.step++;"))
        self.assertLess(src.index("tap.layers[tap.step]"), src.index("(1 << tap.step)"))
        self.assertIn("state.step=0;", src)
        for j, layer in enumerate(p.SITES):
            self.assertEqual(p.single(layer), 1 << j)

    def test_year_controls(self):
        import dense_finish_year as annual

        jobs = list(annual.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 9)
        for k in a.LAYOUTS:
            prior = annual.marker(k, annual.START)
            for arm in annual.ORDER:
                path = annual.marker(k, arm)
                req = next(j.requires for j in jobs if j.marker == path)
                self.assertIn(prior, req)
                self.assertIn(annual.q.study.marker(k, arm, annual.q.v.TOOLS), req)
                prior = path

    def test_exchange(self):
        d = {str(i): [i, 1] for i in range(4)}
        models = e.replacements(b"abcd", b"1234", d, (0, 1, 3))
        self.assertEqual(
            models,
            {"high": b"a234", "weak": b"1b34", "low": b"123d", "reverse": b"1bcd"},
        )
        for offset in ([3, 2], [0, 0], [-1, 2]):
            with self.assertRaises(ValueError):
                e.transfer(b"abcd", b"1234", offset)
        with self.assertRaises(ValueError):
            e.replacements(b"abcd", b"1234", d, (0, 1, 0))

    def test_partial_restore(self):
        with TemporaryDirectory() as folder:
            x = Path(folder) / "observer"
            y = Path(folder) / "reopened"
            for name in (x, y):
                with name.open("wb") as fp:
                    fp.truncate(p.STEP * u.N)
            with y.open("r+b") as fp:
                fp.seek(4 * p.STEP + 3 * p.ROW)
                fp.write(b"X")
            p.same(x, 0, y, 3 * p.ROW)
            with self.assertRaises(ValueError):
                p.same(x, 0, y, 3 * p.ROW + 1)

    def test_frozen_paths(self):
        js = [
            *p.jobs(),
            *e.jobs(),
            *r.trial.study.jobs("tools"),
            *r.trial.study.jobs("reason"),
        ]
        self.assertEqual(len({j.marker for j in js}), 40)
        first = p.path(a.WIDE, u.FIND)
        for k in a.LAYOUTS:
            repeat = next(j for j in js if j.marker == p.path(k, u.REPEAT))
            self.assertIn(first, repeat.requires)
            reasoning = next(
                j for j in js if j.marker == r.trial.study.marker(k, e.HIGH, "reason")
            )
            self.assertIn(
                r.trial.study.marker(k, r.trial.st.RESET, "tools"), reasoning.requires
            )

    def test_aggregate(self):
        x = synthetic([0] * 48)
        lines = r.details(
            a.WIDE, u.FIND, {"original": x, "dual": x, "12": x}, (0, 2, 12)
        )
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(z.count("|") == 15 for z in lines))
