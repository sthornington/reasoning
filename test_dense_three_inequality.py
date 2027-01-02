import unittest

import dense_three_inequality_report as r

m = r.m


class TransferTests(unittest.TestCase):
    def test_paired(self):
        qs = m.data.examples(["Q" + str(i) for i in range(24)])
        self.assertEqual(len(qs), 768)
        for i, x in enumerate(qs):
            self.assertEqual(x["word"], i // 4 % 4)
            self.assertEqual(x["order"], i // 16 % 2)
            self.assertEqual(x["unit"], i // 32)
            self.assertEqual(x["gold"], qs[i ^ 16]["gold"])
            self.assertNotEqual(x["gold"].split()[0], qs[i ^ 2]["gold"].split()[0])
            self.assertNotEqual(x["gold"].split()[0], qs[i ^ 1]["gold"].split()[0])
            self.assertEqual(
                x["user"].splitlines()[0], qs[i ^ 1]["user"].splitlines()[0]
            )
            self.assertEqual(
                x["user"].splitlines()[1:], qs[i ^ 2]["user"].splitlines()[1:]
            )
        score = r.hits(qs, [(q["gold"], i != 3) for i, q in enumerate(qs)])
        signs, good = score
        labels = r.breakdown(qs, "s", "edit", good, signs, signs)
        self.assertEqual(
            labels[0],
            "| s | edit | All | 768 | 767 | 768 | 767 | 1 | 0 | 1 | 0 | 23 | 1 |",
        )
        self.assertEqual(
            labels[1],
            "| s | edit | New wording | 576 | 576 | 576 | 576 | 0 | 0 | 0 | 0 | 24 | 0 |",
        )
        self.assertEqual(len(good), 767)
        rows, totals = r.summaries("s", "edit", score, signs, signs)
        self.assertEqual(
            rows[0],
            "| s | edit | Familiar | 192 | 191 | 48 | 47 | 48 | 47 | 1 | 0 | 1 |",
        )
        self.assertEqual(totals[0], "| s | edit | 48 | 47 | 48 | 47 | 1 | 0 | 1 |")
        self.assertEqual(totals[1], "| s | edit | 24 | 23 | 24 | 23 | 1 | 0 | 1 |")
        with self.assertRaises(ValueError):
            r.groups({768})

    def test_design(self):
        for c in m.fit.f.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 7)
            self.assertEqual(jobs[-1].marker, m.trial.marker(c))
            self.assertIn(m.data.REF, jobs[0].requires)
            self.assertEqual(jobs[0].command[-4], m.SCRIPT.name)
            self.assertEqual(m.trial.trial.inputs, m.inputs)
            self.assertNotEqual(m.trial.PANEL, m.parent.trial.PANEL)
            self.assertIn(jobs[-1].marker, set(r.milestones()))
