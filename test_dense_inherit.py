import unittest

import dense_inherit_report as report

run, fit = report.run, report.fit


class Inheritance(unittest.TestCase):
    def test_shift_ceiling_respects_question_direction_and_ties(self):
        def scores(z):
            return report.separability([[0, 0, v] for v in z])

        good = [-1, 1, -1, 1, 1, -1, 1, -1]
        self.assertEqual(scores(good), (4, 0, 2, 4, 4, 4))
        self.assertEqual(scores([v + 9 for v in good]), (4, 9, 2, 4, 0, 4))
        self.assertEqual(scores([-v for v in good]), (4, 0, -2, 0, 0, 0))
        self.assertEqual(scores([0] * 8), (4, 0, 0, 0, 0, 0))
        # A shared endpoint cannot score either pair on a strict comparison.
        self.assertEqual(scores([0, 2, 0, 2, 1, 1, 1, 1])[-1], 2)
        with self.assertRaises(ValueError):
            scores(good[:-1])

    def test_unanswered_does_not_agree_with_nonverdict(self):
        card, other = fit.cap.cases.CARD, fit.cap.cases.CLEAN
        observed = report.openings(
            [("YES 1", 1, True), ("  NO", 1, True), ("NO", 1, True), ("", 1, False)],
            [{"form": q} for q in (card, card, other, card)],
            [report.sweep.YES, report.sweep.NO, -1],
        )
        self.assertEqual(observed, [3, 2, 2, 2])

    def test_pair_controls_use_established_files(self):
        for parcel, controls in ((True, run.parcels), (False, run.check)):
            test = run.paired(parcel)
            for name in (run.check.TEACHER, "guided-23-joint", "peak-23-joint"):
                self.assertEqual(test.marker(name), controls.stage().marker(name))
            for w in run.paired_jobs(parcel):
                self.assertEqual(w.command[-2], "parcels" if parcel else "exhibits")
                self.assertEqual(w.marker, test.marker(w.command[-1]))
                self.assertNotIn(
                    w.marker,
                    {controls.stage().marker(name) for name in controls.stage().ARMS},
                )

    def test_replay_dependencies_and_keys(self):
        jobs = list(run.sequence())
        self.assertEqual(len(jobs), 42)
        self.assertEqual(len({w.key for w in jobs}), len(jobs))
        index = {w.marker: j for j, w in enumerate(jobs)}
        self.assertEqual(len(index), len(jobs))
        for i, w in enumerate(jobs):
            self.assertTrue(all(index.get(p, -1) < i for p in w.requires))
            if w.key.endswith("-revert"):
                self.assertTrue(
                    all(any(p.stem.endswith(a) for p in w.requires) for a in fit.RULES)
                )

    def test_cross_both_factors_after_nonmonotone_slice(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run numerical checks in the offline image")
        a, b = fit.A, fit.B
        wide = {a: np.zeros((32, 8448)), b: np.zeros((8, 32)), "other": np.ones(1)}
        wide[a][4:19] = np.arange(8448)
        wide[b][:, 4:19] = 7
        small = {a: np.zeros((32, 512)), b: np.zeros((8, 32)), "other": np.ones(1)}
        sections = {a: 25, b: 25, "other": None}
        keep = [[32, 1]] * 26
        sliced, changed = fit.slice_donor(wide, small, sections, keep)
        self.assertEqual(changed, list(range(4, 19)))
        self.assertEqual(sliced[a][4, 0], 32 * 256)
        self.assertEqual(sliced[a][4, 256], 256)
        result = {}
        for arm in fit.RULES:
            update = fit.cross(small, sliced, arm)
            result[arm] = update[b] @ update[a]
        self.assertFalse(small[a].any())
        self.assertFalse(small[b].any())
        np.testing.assert_array_equal(
            result[fit.ALL], result[fit.VERDICT] + result[fit.CITATION]
        )
        np.testing.assert_array_equal(
            result[fit.VERDICT], sliced[b][:, 4:6] @ sliced[a][4:6]
        )
        for ids in ([1, 1], [1, 33], [], [-1]):
            with self.assertRaises(ValueError):
                fit.slice_donor(wide, small, sections, [ids] * 26)
        small[b][0, 24] = 1
        with self.assertRaises(ValueError):
            fit.slice_donor(wide, small, sections, keep)
        small[b][0, 24] = 0
        small["other"] *= 2
        with self.assertRaises(ValueError):
            fit.slice_donor(wide, small, sections, keep)
