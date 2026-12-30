"""Controls for representing the contrast, selecting evidence and shipping edits."""

from unittest import TestCase

import rule_vote_depth as d
import rule_vote_rank as rank
import rule_vote_swap as swap


class VoteLayers(TestCase):
    def test_subtraction_and_normalization(self):
        terms, err = d.amounts(
            [(1.0, 0.0), (1.0, 2.0)],
            (2.0, 8.0, 4.0, 1.0, 0.0, 0.0),
            [1.0, 2.0],
            [1.0, 0.125],
            [0.0, 0.0],
        )
        self.assertEqual(terms, [2.0, 1.0, 0.0])
        self.assertEqual(err, 0.0)
        self.assertRaises(
            ValueError,
            d.amounts,
            [(1.0, 2.0)],
            (2.0, 7.0, 4.0, 1.0, 0.0, 0.0),
            [1.0, 2.0],
            [1.0, 0.125],
            [0.0, 0.0],
        )

    def test_contrast_subtracts_subject_and_neighbors(self):
        scores = [0.0] * 18
        for i in (1, 4, 7, 10, 13, 16):
            scores[i] += 1
        self.assertEqual(d.contrast(scores), (1.0, 1.0, 0.0))
        scores[13] += 5
        scores[4] += 2
        self.assertEqual(d.contrast(scores), (6.0, 3.0, 3.0))
        scores[17] += 2
        self.assertEqual(d.contrast(scores), (6.0, 3.0, 4.0))

    def test_forbidden_term_and_directions(self):
        sample = [[0.0, 0.0, 1.0] for _ in range(53)]
        sample[0] = sample[52] = [99.0, 99.0, 99.0]
        sample[46] = [6.0, 0.0, 4.0]
        sample[45] = [0.0, 0.0, 3.0]
        sample[47] = [7.0, 0.0, 2.0]
        sample[14] = sample[25] = [0.0, 0.0, -0.01]
        selection = d.select(sample)
        self.assertEqual(
            selection, [["attention", 46, 14, 46], ["feed-forward", 45, 25, 47]]
        )
        plan = list(swap.order(selection))
        self.assertEqual(len(plan), 2944)
        self.assertEqual(sum(i == j for i, j, _ in plan), 640)
        edits = {(i, j, s) for i, j, s in plan if i != j}
        self.assertEqual(len(edits), 8 * 288)
        for i, j, s in edits:
            self.assertIn((j, i, s), edits)
            self.assertEqual(i // 3, j // 3)
            self.assertEqual({i % 3, j % 3}, {1, 2})

    def test_selection_requires_complete_pairs_in_discovery(self):
        yes = [2.0, 0.0, 100.0, -1.0]
        no = [0.0, 2.0, 100.0, -1.0]
        idx = [13, 31, 49, 67, 229]
        base = [no] * 432
        for i in idx:
            base[i] = yes
        high = {str(i): no for i in idx}
        quiet = {str(i): yes for i in idx}
        student = {i + 1 for i in idx}
        teacher = student | set(idx)

        def trial(s, t, h=high, q=quiet):
            return rank.selection(t, s, base, {"46": h, "14": q})

        result = trial(student, teacher - {67})
        self.assertTrue(result["passed"])
        self.assertEqual(result["indices"], idx[:3])
        self.assertFalse(trial(student, teacher - {67, 50})["passed"])
        self.assertFalse(trial(student - {32}, teacher - {67})["passed"])
        self.assertFalse(trial(student, teacher, high, high)["passed"])
        self.assertFalse(trial(student, teacher, quiet, high)["passed"])
        self.assertFalse(trial(set(), set())["passed"])

    def test_gating_restoration_and_paths(self):
        import campaign
        import rule_anchor_trial as t
        import rule_vote_finish as fin
        import rule_vote_keys as k

        jobs = {j.key: j for j in campaign.sequence_jobs()}
        deps = jobs["vote-attention-fit"].requires
        for p in (k.DONE, swap.DONE, fin.marker("teacher", "deliberating")):
            self.assertIn(p, deps)
        for item in (*rank.ARMS, rank.reset):
            self.assertIn(rank.PASS, jobs["vote-check-" + item].requires)
            for panel in ("direct", "year"):
                self.assertIn(rank.PASS, jobs[f"rule-anchor-{item}-{panel}"].requires)
                self.assertIn(t.marker(rank.PARENT, panel), t.job(item, panel).requires)
        for arm in rank.ARMS:
            self.assertIn(
                fin.marker(arm, "direct"), jobs["vote-check-" + rank.reset].requires
            )
            self.assertNotEqual(rank.path(arm), rank.v.ADAPTER)
            self.assertEqual(rank.model(arm), rank.v.BASE)

    def test_independent_answer_sets(self):
        import rule_vote_unseen as u

        new = u.cases()
        self.assertEqual(len(new), 864)
        self.assertEqual(len({g[1] for q, g in new}), 24)
        old = u.fin.cases()
        self.assertTrue({g[1] for q, g in old}.isdisjoint(g[1] for q, g in new))
        data = {"replies": [[" ".join(gold), 10, True] for q, gold in new]}
        sets = u.summary(data, "direct")
        self.assertEqual(len(sets["Replies"]), 864)
        self.assertEqual(len(sets["Wind all"]), 24)
        data["replies"][31][0] = "YES 000 1.2"
        sets = u.summary(data, "direct")
        self.assertEqual(len(sets["Wind strictly under"]), 23)
        self.assertEqual(len(sets["Wind all"]), 23)
        self.assertEqual(len(sets["Wind below"]), 24)
        self.assertEqual(len(sets["Quake all"]), 24)
        self.assertIn(u.rank.PASS, list(u.jobs())[1].requires)

    def test_real_screen_selects_reply_indices_not_summary_names(self):
        from unittest.mock import patch

        import rule_vote_finish as fin
        import rule_vote_keys as k

        yes = [2.0, 0.0, 100.0, -1.0]
        no = [0.0, 2.0, 100.0, -1.0]
        idx = [13, 31, 67]
        base = [no] * 432
        texts = [["NO", 2, True] for _ in base]
        for i in idx:
            base[i] = yes
            texts[i] = ["YES", 2, True]
        groups = {"46": {str(i): no for i in idx}, "14": {str(i): yes for i in idx}}
        teacher = ({"Replies": set(range(432))}, []), {}
        student = ({"Replies": set(range(432)) - set(idx)}, []), {"replies": texts}
        with (
            patch.object(fin, "checked", side_effect=[teacher, student]),
            patch.object(k.gpu, "checked", return_value={"cross": base}),
            patch.object(k.swap, "checked", return_value={"scores": groups}),
        ):
            self.assertEqual(rank.screen()["indices"], idx)
