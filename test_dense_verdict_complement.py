"""Both operator directions require the original citation and identical inputs."""

import unittest

import dense_verdict_complement as c


class Comparison(unittest.TestCase):
    def test_groups(self):
        for cases in (
            c.baseline.cases.cases(),
            c.teacher.cold.cases(),
            list(c.teacher.month.m.cases())[16 * 48 :],
        ):
            cases = list(cases)
            exact = [
                [f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 10, True]
                for q in cases
            ]
            rows = c.analyze(cases, exact, 24)
            for _, n, yes, no, own, kept, added, lost, out in rows:
                self.assertEqual(
                    (n, yes + no, own, kept, added, lost, out), (n, n, n, n, 0, 0, n)
                )
            self.assertEqual(sum(v[1] for v in rows), len(cases))
            self.assertEqual(c.analyze(cases[::-1], exact[::-1], 24), rows)

    def test_nonanswers_are_never_inverted(self):
        qs = list(c.teacher.cold.cases())[:2]
        low = qs[1]
        self.assertFalse(low["above"])
        reply = [f"YES {low['card']} {low['value'] / 10:.1f}", 10, True]
        for fail in [["", 24, False], ["NO 0 0.0", 10, True], ["YES", 1, True]]:
            rows = c.analyze(qs, [fail, reply], 24)
            self.assertEqual(rows[0][-5:], [1, 0, 0, 1, 0])
            self.assertEqual(rows[1][-5:], [0, 0, 1, 0, 1])
        for q in [
            qs[0],
            dict(low, gold="NO"),
            dict(low, user=low["user"] + "x"),
            dict(low, value=123),
        ]:
            with self.assertRaises(ValueError):
                c.analyze([qs[0], q], [reply] * 2, 24)

    def test_shared_bias(self):
        import dense_budget_force as f

        records = {k: {f.e.ORDERS[0]: []} for k in (f.BEST, f.OTHER)}
        for q in c.baseline.cases.cases():
            # A common offset pushes every gap above zero.
            gap = 3.0 if q["gold"] == "YES" else 1.0
            for mode, token, label in [(f.BEST, f.YES, "YES"), (f.OTHER, f.NO, "NO")]:
                text = f"{label} {q['card']} {q['value'] / 10:.1f}"
                records[mode][f.e.ORDERS[0]].append(
                    [[f.YES, gap, 0, token], [text, 10, True]]
                )
        result = c.margins(records)
        self.assertEqual(len(result["original"]["solved"]), 120)
        self.assertEqual(len(result["difference"]["solved"]), 240)
        self.assertEqual(result["difference"]["ties"], 0)
        self.assertEqual(result["reflected"]["ties"], 192)
        self.assertEqual(len(result["reflected"]["solved"]), 144)
        self.assertEqual(len(result["at least"]["solved"]), 144)
        self.assertEqual(len(result["less than"]["solved"]), 96)
        stats = {
            "hits": {f.BEST: result["original"]},
            "binary": {
                i for i, q in enumerate(c.baseline.cases.cases()) if q["gold"] == "YES"
            },
        }
        self.assertEqual(len(c.margin_rows("test", records, stats)), 5)
        self.assertEqual(
            c.citation_row("test", records, {"oracle": set(range(240))}),
            "| test | 0 | 0 | 0 | 0 | 0 | 240 |",
        )
        # Supplying the opposite verdict must not import its partner's citation.
        records[f.OTHER][f.e.ORDERS[0]][0][1][0] = "NO 000 1.0"
        self.assertEqual(len(c.margins(records)["difference"]["solved"]), 239)
        self.assertEqual(
            c.citation_row("test", records, {"oracle": set(range(1, 240))}),
            "| test | 0 | 0 | 1 | 0 | 0 | 239 |",
        )
