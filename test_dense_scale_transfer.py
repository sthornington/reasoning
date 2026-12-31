"""Guard the development splits and exact same-case comparisons on new tasks."""

from unittest import TestCase

import numpy as np

import dense_scale_reader_sites as sites
import dense_scale_stop as stop
import dense_scale_transfer_report as r

t = r.t


class Transfer(TestCase):
    def test_response_and_stop(self):
        qs = t.generate(300)[t.s.TEST]
        n = len(qs)
        answers = [(q.uid, q.answer, 2, True, "direct") for q in qs]
        wins = [stop.TOKENS[q.answer] for q in qs] + [stop.EOS] * (2 * n)
        rows = stop.extend(qs, [[i] for i in range(n)])
        self.assertEqual(len(rows), 3 * n)
        self.assertEqual(rows[0] + [stop.options(qs[0])[0]], rows[n])
        self.assertEqual(stop.metrics(qs, answers, wins, t.KINDS), [n] * 9 + [0] * 4)
        answers[0] = (qs[0].uid, "", 24, False, "direct")
        wins[n] = wins[2 * n] = 1
        self.assertEqual(stop.metrics(qs, answers, wins, t.KINDS)[-4:], [1, 1, 1, 0])
        wins[0] = 1
        self.assertEqual(stop.metrics(qs, answers, wins, t.KINDS)[-4:], [1, 0, 0, 0])
        self.assertRaises(ValueError, stop.metrics, qs, answers, wins[:-1], t.KINDS)
        jobs = list(stop.jobs())
        self.assertTrue(all(job.marker in jobs[-1].requires for job in jobs[:-1]))

    def test_groups(self):
        for seed in (5, 12):
            data = t.generate(seed)[t.s.TEST]
            self.assertEqual(data, t.generate(seed)[t.s.TEST])
            self.assertEqual(len(data), 384)
            answers = [(q.uid, q.answer, 1, True, "direct") for q in data]
            score, parts = r.score(data, answers, t.KINDS)
            self.assertEqual(score, [384, 384, 384, 192, 0, 96, 32])
            self.assertEqual(list(map(len, parts.values())), [384, 192, 96, 32])
            self.assertEqual(
                r.score(data, answers, t.KINDS[1:])[0], [288, 288, 288, 144, 0, 72, 24]
            )
            answers[0] = (data[0].uid, data[0].answer, 1, False, "direct")
            score, hits = r.score(data, answers, t.KINDS)
            self.assertEqual(score, [384, 383, 383, 191, 0, 95, 31])
            for _, counts in r.movements(
                {"old": (None, parts), "new": (None, hits)}, "old", "new", (None, parts)
            ):
                self.assertEqual(counts[-3:], [0, 1, 0])
            self.assertRaises(ValueError, r.score, data, answers[::-1], t.KINDS)
            self.assertRaises(ValueError, r.score, data[1:], answers[1:], t.KINDS)

    def test_semantics(self):
        self.assertTrue(t.reach([(1, 2), (2, 1), (2, 3)], 1, 3))
        self.assertFalse(t.reach([(1, 2), (2, 1), (3, 2)], 1, 3))
        self.assertEqual(len(t.ARMS), 6)
        self.assertIn(t.student().marker(t.c.RESET), next(t.jobs(t.TEACHER)).requires)
        tasks = []
        for mode in [t.DIRECT, t.LONG]:
            jobs = list(t.jobs(mode))
            self.assertTrue(all(k.marker in jobs[-1].requires for k in jobs[:-1]))
            if mode == t.LONG:
                self.assertTrue(
                    all(t.teacher().marker(t.s.TEST) in job.requires for job in jobs)
                )
            tasks.extend(jobs)
        self.assertEqual(len({job.marker for job in tasks}), 12)

    def test_choice(self):
        scores = [
            [[88, 50, 9, 3], [40, 2, 7, 2, 12]],
            [[102, 50, 8, 3], [36, 2, 6, 2, 16]],
        ]
        self.assertEqual(sites.choose(scores), [1, 0])
        scores[0][0][-1] = 4
        scores[1][1][3] = 3
        self.assertEqual(sites.choose(scores), [0, 1])

    def test_leave_name_out(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=(192, 32))
        y = rng.normal(size=(192, 4))
        ids = np.array(t.d.x.HISTORY)
        first = sites.held_names(a, y, ids)
        y[:16] *= 0
        second = sites.held_names(a, y, ids)
        np.testing.assert_array_equal(first[:16], second[:16])
        self.assertGreater(np.linalg.norm(first[16:] - second[16:]), 0.01)
        self.assertRaises(ValueError, sites.held_names, a, y, ids * 0)
