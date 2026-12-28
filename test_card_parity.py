"""Verify paired replay aggregation and handoff to deployed generation."""

import unittest

import card_parity as p


class Parity(unittest.TestCase):
    def test_grouping(self):
        book = p.unpack([[True, True, True] for _ in range(120)])
        self.assertEqual(p.tally(book, "Original", 2), [12, 12, 12, 12, 12])
        book["missing2"][1] = [True, True, False]
        book["wrong2"][2] = [True, False, False]
        self.assertEqual(p.tally(book, "Two cards", 2), [12, 11, 11, 10, 10])
        self.assertEqual(p.tally(book, "Original", 2), [12, 11, 12, 11, 11])
        self.assertEqual(p.tally(book, "Three cards", 2), [12, 12, 12, 12, 12])
        self.assertEqual(p.tally(book, "Two cards", 0), [12, 12, 12, 12, 12])
        self.assertRaises(ValueError, p.unpack, [[True, False, True]] * 120)

    def test_missing(self):
        cache = p.Openings()
        cache.add("q", [123, 456])
        self.assertEqual(cache.values, {"q": 123})
        self.assertRaises(ValueError, cache.add, "q", [123])
        self.assertRaises(ValueError, cache.add, "r", [])

    def test_queue(self):
        import campaign

        jobs = list(campaign.plan())
        indices = {task.marker: i for i, task in enumerate(jobs)}
        for n in p.z.t.WIDTHS:
            for k in p.files(n):
                work = p.job(k)
                self.assertEqual(jobs[indices[work.marker]], work)
                self.assertLess(indices[work.requires[0]], indices[work.marker])
