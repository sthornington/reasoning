"""Protect the all-position donor controls and criteria."""

import unittest

import dense_stream_entry as e


class EntryTests(unittest.TestCase):
    def table(self):
        return {
            a: {
                "error": [0.2 if a == "parent" else 0.0] * 8,
                "matched": 110 if a == "parent" else 100,
                "gained": 13 if a == "parent" else 0,
                "lost": 3 if a == "parent" else 0,
            }
            for a in e.ORDER
        }

    def test_all_four_changed_signals_and_winner_count_required(self):
        d = self.table()
        self.assertEqual(e.compare(d), [True, True])
        d["shift"]["error"][7] = 0.2
        self.assertEqual(e.compare(d), [False, True])
        d["shift"]["matched"] = 110
        d["shift"]["gained"] = 10
        self.assertEqual(e.compare(d), [False, False])

    def test_reject_mismatched_agreement_and_changed_restore(self):
        d = self.table()
        d["parent"]["lost"] += 1
        with self.assertRaises(ValueError):
            e.compare(d)
        d = self.table()
        d["restore"]["error"][4] = 0.01
        with self.assertRaises(ValueError):
            e.compare(d)

    def test_hook_is_single_use_and_requires_all_positions(self):
        for wide, width in ((True, 3072), (False, 2816)):
            s = e.source(wide)
            self.assertIn(f"constexpr int dim = {width},", s)
            self.assertIn("ggml_nelements(t) == dim*tokens", s)
            self.assertEqual(s.count("entry.apply(t);"), 1)
            self.assertLess(s.index("entry.apply(t);"), s.index("tap.last[s].data()"))
            self.assertIn("entry.visits==1", s)
            self.assertIn("entry.close();", s)

    def test_only_score_after_rollback(self):
        jobs = {w.marker: w for w in e.jobs()}
        self.assertEqual(len(jobs), 11)
        for k in e.live.fold.LAYOUTS:
            restore = e.marker(k, "restore")
            self.assertIn(restore, jobs[e.score_file(k)].requires)
            for arm in e.ORDER[:-1]:
                self.assertIn(e.marker(k, arm), jobs[restore].requires)
                self.assertIn(e.live.marker(k), jobs[e.marker(k, arm)].requires)
