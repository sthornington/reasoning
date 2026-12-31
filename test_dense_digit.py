import unittest
from itertools import chain

import dense_digit_report as report
import dense_digit_trial as trial

f = trial.fit


class DigitRepairTests(unittest.TestCase):
    def test_same_budget_both_possible_verdicts(self):
        for arm, positions in [(f.FIRST, (2, 6)), (f.LATER, (3, 8))]:
            wanted = {10 * i + pos for i in range(320) for pos in positions}
            sites = f.sites(arm)
            self.assertEqual(set(sites), wanted)
            self.assertEqual(len(sites), 640)
        self.assertTrue(set(f.sites(f.FIRST)).isdisjoint(f.sites(f.LATER)))

    def test_changes_count_only_pairs_of_valid_replies(self):
        from itertools import product

        from dense_clutter_report import differences

        all_cases = set(product(range(12), (-1, 1), (-2, 2), (True, False)))
        correct = {item for item in all_cases if (item[1] > 0) == item[3]}
        record = {"answered": all_cases, "yes": correct, "solved": all_cases}
        self.assertEqual(differences(record), [48, 48, 48, 48, 0, 48, 48, 48, 48])
        record.update(yes=set(), solved=all_cases - correct)
        self.assertEqual(differences(record), [48, 0, 0, 48, 0, 24, 48, 0, 0])
        record["answered"] = all_cases - {next(iter(correct))}
        self.assertEqual(differences(record), [47, 0, 0, 47, 0, 24, 47, 0, 0])
        record["solved"] = all_cases
        with self.assertRaises(ValueError):
            differences(record)

    def test_first_intrusion_excludes_opening_and_ties(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Numerical checks run in the offline image")
        scores = np.zeros((160, 10, 15))
        scores[:, :, 9] = 2
        labels = np.full((160, 10), 9)
        scores[0, 2, 0] = scores[0, 3, 1] = scores[1, 6, 1] = 3
        scores[2, 0, 1] = 4
        scores[2, 4, 0] = 2
        scores[3, 5, 7] = 8
        self.assertEqual(f.forecast(scores, labels), [2, 6] + [0] * 158)
        with self.assertRaises(ValueError):
            f.forecast(scores[:159], labels)
        scores[1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            f.forecast(scores, labels)

    def test_timeouts_and_invalid_answers_are_distinct(self):
        flags = [0, 2, 6, 2, 0]
        self.assertEqual(
            report.compare(flags, {0, 2}, {0, 1, 2}), [3, 2, 1, 2, 1, 3, 2, 1, 1]
        )
        with self.assertRaises(ValueError):
            report.compare(flags, {1}, set())
        with self.assertRaises(ValueError):
            report.compare(flags, set(), {len(flags)})

    def test_physical_rollback_and_shared_original(self):
        panels = (*trial.t.PANELS, trial.PLAY)
        jobs = list(chain(f.jobs(), trial.heldout(), *(trial.jobs(p) for p in panels)))
        needs = {w.marker: w.requires for w in jobs}
        self.assertEqual(len(jobs), 26)
        self.assertEqual(len(needs), len(jobs))
        self.assertEqual(len({w.key for w in jobs}), len(jobs))
        previous = chain(trial.check.jobs(), *(trial.source.jobs(p) for p in panels))
        self.assertTrue(set(needs).isdisjoint(w.marker for w in previous))
        fresh = trial.fresh()
        for k in f.FILES:
            study = trial.stage(k)
            self.assertIs(study.action, f.cap.models(k)[2])
            self.assertIs(study.stages()[1].base, f.cap.models(k)[3].base)
            for p in panels:
                rollback = study.marker(k, f.RESET, p)
                for arm in f.RULES:
                    self.assertIn(study.marker(k, arm, p), needs[rollback])
            name = f"{k}-joint"
            self.assertEqual(fresh.marker(name), trial.check.stage().marker(name))
            rollback = fresh.marker(f"{k}-{f.RESET}")
            for arm in ("joint", *f.RULES):
                self.assertIn(fresh.marker(f"{k}-{arm}"), needs[rollback])
