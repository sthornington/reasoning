import unittest

import dense_three_month_report as r

data, t = r.data, r.t


class MonthTests(unittest.TestCase):
    def test_subject_sensitivity_includes_only_teacher_hits(self):
        questions = [{"subject": i // 96} for i in range(1152)]
        before = {1, 96, 97, 210}
        after = {1, 2, 3, 4}
        teacher = {1, 2, 3, 4, 96, 97}
        self.assertEqual(
            r.sensitivity(questions, before, after, teacher), [1, 1, 10, 1, -2, 3]
        )
        with self.assertRaises(ValueError):
            r.sensitivity(questions[1:], before, after, teacher)

    @classmethod
    def setUpClass(cls):
        cls.qs = data.examples(["subject" + str(i) for i in range(24)])

    def test_pair_counts(self):
        self.assertEqual(len(self.qs), 1152)
        self.assertEqual(len({q["user"] for q in self.qs}), 1152)
        all_hits = set(range(data.N))
        self.assertEqual(
            r.summary(all_hits, self.qs),
            [1152, 576, 384, 192, 576, 192, 576, 192, 96, 576],
        )
        self.assertEqual(r.summary(set(), self.qs), [0] * 10)
        only_before = {i for i, q in enumerate(self.qs) if q["offset"] <= 0}
        self.assertEqual(r.summary(only_before, self.qs)[4:8], [576, 192, 192, 0])
        with self.assertRaises(ValueError):
            r.summary({-1}, self.qs)

    def test_dates_and_placement(self):
        for i, q in enumerate(self.qs[: data.HALF]):
            v = self.qs[i + data.HALF]
            self.assertEqual(q["gold"], v["gold"])
            self.assertEqual(q["system"], v["system"])
            self.assertEqual(
                sorted(q["user"].splitlines()), sorted(v["user"].splitlines())
            )
            self.assertNotEqual(q["user"], v["user"])
            self.assertEqual((q["placement"], v["placement"]), (0, 2))
            self.assertEqual(q["gold"].startswith("FACT "), not q["has"])
            self.assertEqual(
                q["gold"].startswith("WEB "), bool(q["has"] and q["offset"])
            )
            if q["has"] and q["offset"]:
                date = q["gold"].split()[1]
                obs = q["user"].splitlines()[1].split()[1].strip(".")
                self.assertEqual(date[:-2], obs[:-2])
                self.assertEqual(int(obs[-2:]) - int(date[-2:]), q["offset"])
        for k in (-1, 1):
            chosen = data.select_eight(self.qs, k)
            self.assertEqual([q["offset"] for q in chosen], [k, k, 0, 0] * 192)
        with self.assertRaises(ValueError):
            data.select_eight(self.qs[:-1], -1)

    def test_frozen_replay(self):
        vals = {a: [([1, 2], "x")] * data.N for a in t.ORDER}
        t.validate(vals)
        vals[t.LABEL][2] = ([1, 3, 2], "y")
        with self.assertRaises(ValueError):
            t.validate(vals)
        vals[t.LABEL][2] = ([7, 3, 2], "y")
        t.validate(vals)
        vals[t.RESET][2] = ([7, 3, 2], "y")
        with self.assertRaises(ValueError):
            t.validate(vals)

    def test_same_files(self):
        for c in t.fit.a.CUTS:
            self.assertEqual(t.head(c, t.BASE), t.head(c, t.RESET))
            self.assertEqual(t.head(c, t.LABEL), t.prev.head(c, t.prev.LABEL))
            self.assertEqual(t.head(c, t.TEACHER), t.prev.head(c, t.prev.TEACHER))
            self.assertEqual(t.head(c, t.WEIGHTED), t.fit.head(c, t.fit.TEACHER))
            jobs = list(t.jobs(c))
            self.assertEqual(len(jobs), len(t.ORDER))
            self.assertIn(data.REF, jobs[0].requires)
            self.assertEqual(jobs[-1].marker, t.marker(c))
            self.assertEqual(len({t.head(c, k) for k in t.ORDER}), 6)
            self.assertTrue(all(j.marker.is_relative_to(t.ROOT) for j in jobs))
