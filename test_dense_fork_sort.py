import unittest
from unittest.mock import patch

import dense_fork_sort_report as rep
from test_dense_rule_fork import stream

m, pack, t = rep.m, rep.pack, rep.trial


class ForkSort(unittest.TestCase):
    def test_loss_categories(self):
        facts = {
            "minimal": False,
            "correct": False,
            "first": False,
            "sufficient": False,
        }
        need = ("facts", "web")
        self.assertEqual(rep.first_failure(facts, need, "web"), "web before facts")
        self.assertEqual(rep.first_failure(facts, (), "web"), "other first")
        facts["first"] = True
        self.assertEqual(rep.first_failure(facts, need, "facts"), "incomplete")
        facts["sufficient"] = True
        self.assertEqual(rep.first_failure(facts, need, "facts"), "final")
        facts.update(first=False, correct=True)
        self.assertEqual(rep.first_failure(facts, need, "web"), "nonminimal")
        facts["minimal"] = True
        self.assertEqual(rep.first_failure(facts, need, "facts"), "solved")

    def test_new_calibration(self):
        qs = m.questions()
        self.assertEqual(len(qs), 224)
        self.assertEqual(len({q.prompt for q in qs}), 224)
        for i, q in enumerate(qs):
            self.assertEqual(q.prompt.count("The holder is"), 6)
            self.assertEqual(q.scores.count(q.required), 1)
            self.assertIn(q.required, (2, 4))
            self.assertEqual(q.answer, q.names[q.scores.index(q.required)])
            self.assertEqual(tuple(6 - z for z in q.scores), qs[i ^ 2].scores)
            if not i % 2:
                self.assertEqual(
                    q.prompt.replace("Exactly two", "Exactly four"), qs[i + 1].prompt
                )

    def test_same_budgets(self):
        scores = list(range(26))
        out = m.choose(scores, scores[::-1])
        expected = [2773736448, 1320449280]
        for key in m.MIXED:
            chosen = out[key]
            self.assertEqual(len(chosen), 6)
            self.assertEqual(len(set(chosen) & set(pack.ADAPTED)), 4)
            spec = pack.shape(chosen)
            self.assertEqual(spec["parameters"], expected[0])
            self.assertEqual(spec["payload"], expected[1])
            self.assertEqual(spec["widths"].count(pack.FULL), 6)
        self.assertEqual(out[m.STRONG], sorted(z[-1] for z in m.buckets()))
        self.assertEqual(out[m.LOW], out[m.SILENCE])
        self.assertEqual(pack.shape([])["parameters"], 2632137728)
        self.assertEqual(pack.shape([])["payload"], 1259541760)
        for bad in ([0, 1], [1] * 6, list(range(6))):
            with self.assertRaises(ValueError):
                pack.shape(bad)

    def test_no_answer_or_check_leakage(self):
        f = m.f
        records = f.decode(f.SITE, stream(f.SITE))
        before = m.measure(records)
        for i, rec in enumerate(records):
            rec[0][0] = "other"
            if i >= 112:
                rec[3][5] = [1, 987.0]
                rec[3][6] = [1, 987.0]
        other = m.measure(records)
        self.assertEqual(before["plans"], other["plans"])
        self.assertEqual(before["halves"][0], other["halves"][0])
        self.assertNotEqual(before["halves"][1], other["halves"][1])
        for line in rep.selection(other):
            if line.startswith("|"):
                self.assertEqual(line.count("|"), 7)
        with self.assertRaises(ValueError):
            m.measure([[None, -1, 0, []]] * 224)

    def test_registration(self):
        jobs = list(t.jobs())
        self.assertEqual(len({z.key for z in jobs}), 15)
        self.assertEqual(jobs[2].command, ("./run-block-cut", "--fork-sort"))
        self.assertIn(m.RESULT, jobs[2].requires)
        for i in range(6):
            self.assertIn(pack.DONE, jobs[i + 3].requires)
            self.assertIn(jobs[i + 3].marker, jobs[i + 9].requires)
            self.assertIn(jobs[8].marker, jobs[i + 9].requires)
        for i in range(5):
            self.assertIn(jobs[i + 3].marker, jobs[8].requires)
            self.assertIn(jobs[i + 9].marker, jobs[-1].requires)

        self.assertEqual(len({z.marker for z in jobs}), 15)

    def test_held_ranking_stability(self):
        data = m.f.decode(m.f.SITE, stream(m.f.SITE))
        # Distinct scores in every bucket with the same winner in both halves.
        for item in data[2:]:
            for j in range(26):
                item[3][3 + 2 * (2 * j + 1)] = [1, float(j)]
        info = m.measure(data)
        rows = rep.selection_check(info, data)
        self.assertIn("6 of the same six", rows[0])
        for bucket in m.buckets():
            top, second = sorted(bucket, reverse=True)[:2]
            self.assertIn(
                f"| {top} | {top} | {second} | {top - second:.5f} | 28 |", rows
            )
        data[116][3][5][1] += 50
        with self.assertRaises(ValueError):
            rep.selection_check(info, data)

    def test_must_repeat_game_and_path(self):
        def records():
            return {
                key: {"rows": [1], "games": [1], "calls": [[0, [1]]], "divergence": [0]}
                for key in t.p.ORDERS
            }

        x, y = records(), records()
        t.replay_equal(x, y)
        x[t.b.FIRST]["games"] = []
        with self.assertRaises(ValueError):
            t.replay_equal(x, y)
        y[t.b.CHANGED]["divergence"] = [2]
        with self.assertRaises(ValueError):
            t.replay_equal(records(), y)

    def test_report_with_no_scores(self):
        with (
            patch.object(m, "inputs", return_value=[]),
            patch.object(m, "INPUTS") as path,
            patch.object(m, "RESULT") as pending,
        ):
            path.exists.return_value = True
            pending.exists.return_value = False
            self.assertIn("pending", rep.report(None)[-2])


if __name__ == "__main__":
    unittest.main()
