"""Keep complete decision groups, losses and consistent mistakes distinct."""

import unittest

import rule_report as rep


class Report(unittest.TestCase):
    def test_resample_whole_families_separately_by_domain(self):
        self.assertEqual(rep.family_changes([[4, 4], [-1, -1]]), [6, 2, 2, 6, 6])
        self.assertEqual(rep.family_changes([[4, -4], [0, 0]]), [0, 1, 1, -8, 8])
        self.assertEqual(rep.family_changes([[1, 1, 0], [0]]), [2, 2, 0, 0, 3])
        self.assertRaises(ValueError, rep.family_changes, [[], [1]])

    def test_how_instruction_change_failed(self):
        a, b = "one", "three"
        for pair, kind in (
            ((a, b), "right"),
            ((b, a), "reversed"),
            ((a, a), "opposite"),
            ((b, b), "shortcut"),
            (("q", "q"), "other"),
            (("q", b), "changed"),
            (("", b), "missing"),
        ):
            self.assertEqual(rep.pair_outcome(*pair, a, b), kind)

    def test_stopping_record_is_specific_to_task(self):
        rows = [
            {"domain": task, "length": 36, "correct": i % 2 == 0, "done": i != 5}
            for i in range(48)
            for task in rep.r.DOMAINS
        ]
        calls = [(1, [(36, "limit"), (36, "closed")] * 48)]
        data = {"rows": rows, "calls": calls}
        self.assertEqual(rep.duration(data, "logic"), [1728, 1, "–", "–", "24/48", "–"])
        self.assertEqual(
            rep.duration(data, "riddle"), [1728, 1, "–", "24/48", "–", "–"]
        )
        rows[0]["length"] += 1
        self.assertRaises(ValueError, rep.duration, data, "logic")

    def test_deliberation_only_and_direct_only_are_disjoint(self):
        self.assertEqual(
            rep.budget_overlap({0, 1, 2, 3}, {0, 4}, {1, 2}, {0, 2, 3, 4}),
            [4, 3, 1, 1, 1, 3, 2, 1, 1],
        )
        self.assertEqual(
            rep.budget_overlap({1, 2}, set(), None, set()),
            [2, 0, 2, 0, 0, 2, 0, "–", "–"],
        )
        self.assertEqual(list(rep.strong_reference({}, {})), [])

    def test_pairing_uses_only_whole_teacher_successes(self):
        def scores(groups, hits):
            return {"groups": set(groups), "hits": set(hits)}

        teacher = scores(range(10), range(40))
        control = scores([1, 15], range(8))
        edit = scores(range(7), range(3, 44))
        self.assertEqual(
            rep.paired(teacher, control, edit),
            (32, 3, 10, 1, 6, 0, 0.03125),
        )
        self.assertEqual(
            rep.paired(teacher, edit, control),
            (3, 32, 10, 1, 0, 6, 0.03125),
        )
        self.assertIsNone(rep.paired(teacher, control, control)[-1])
        self.assertEqual(rep.paired(teacher, control, scores([2], []))[-1], 1.0)

    def test_only_planned_comparisons_with_complete_files(self):
        results = {
            key: {task: {"groups": set(), "hits": set()} for task in rep.r.DOMAINS}
            for key in rep.r.MODELS
        }
        rows = list(rep.head_to_head(24, results))
        labels = rep.r.MODELS
        comparisons = {
            (labels[edit], labels[control], skill)
            for edit, controls in {
                "track-24-cluedouble": (
                    rep.r.BASE,
                    "track-24-signedminus",
                    "track-24-cluehalf",
                ),
                "track-24-signedminus": (
                    rep.r.BASE,
                    "track-24-factorboth",
                    "track-24-signedplus",
                ),
                "track-24-invartied": (
                    rep.r.BASE,
                    "track-24-factorboth",
                    "track-24-invarplain",
                    "track-24-invarreverse",
                ),
                "track-24-factorboth": (
                    rep.r.BASE,
                    "track-24-gatedone",
                    "track-24-factorclue",
                    "track-24-factorgate",
                    "track-24-factorwrong",
                ),
                "track-24-factorclue": (rep.r.BASE, "track-24-factorgate"),
            }.items()
            for control in controls
            for skill in rep.r.DOMAINS
        }
        for k in (*rep.r.FACTORS, *rep.r.REFITS):
            del results[k]
        earlier = list(rep.head_to_head(24, results))
        self.assertEqual(len(rows), len(earlier) + len(comparisons))
        self.assertEqual(
            {tuple(line.split(" | ")[1:4]) for line in set(rows) - set(earlier)},
            comparisons,
        )
        rows = earlier
        expected = {
            (labels[key], labels[control], skill)
            for key, controls in {
                "rule-remeasure": (
                    rep.r.BASE,
                    "rule-work-bare",
                    "rule-remeasure-flip",
                    "rule-reuse",
                ),
                "rule-reuse": (rep.r.BASE, "rule-work-bare", "rule-reuse-flip"),
            }.items()
            for control in controls
            for skill in rep.r.DOMAINS
        }
        for k in rep.r.REUSE:
            del results[k]
        previous = list(rep.head_to_head(24, results))
        additions = set(rows) - set(previous)
        self.assertEqual(len(rows), len(previous) + len(expected))
        self.assertTrue(set(previous) <= set(rows))
        self.assertEqual(
            {tuple(line.split(" | ")[1:4]) for line in additions}, expected
        )
        rows = previous
        self.assertEqual(len(rows), 60)
        self.assertEqual(len(set(rows)), 60)
        del results["rule-work-bare"]
        rows = list(rep.head_to_head(24, results))
        self.assertEqual(len(rows), 48)
        self.assertEqual(len(set(rows)), 48)
        for k in rep.r.MATCH:
            del results[k]
        self.assertEqual(len(list(rep.head_to_head(24, results))), 38)
        del results["rule-search"]
        self.assertEqual(len(list(rep.head_to_head(24, results))), 30)
        del results["rule-balanced"]
        self.assertEqual(len(list(rep.head_to_head(24, results))), 24)
        del results["rule-reversed"], results["track-24-gatedone"]
        self.assertEqual(len(list(rep.head_to_head(24, results))), 12)
        del results["rule-interaction"]
        self.assertEqual(len(list(rep.head_to_head(24, results))), 4)

    def test_score_shortcut_and_incomplete_groups(self):
        group = rep.r.panels()["eval"][:8]

        def results(answers, domain):
            data = {
                "rows": [
                    {"uid": q.uid, "pred": a, "done": bool(a)}
                    for q, a in zip(group, answers, strict=True)
                ]
            }
            hits = {q.uid: q.answer == a for q, a in zip(group, answers, strict=True)}
            return rep.scored(group, data, hits, domain)

        all_ok = [q.answer for q in group]
        for domain in rep.r.DOMAINS:
            self.assertEqual(results(all_ok, domain)["scores"], [4, 4, 2, 2, 2, 1, 0])
            swapped = [group[i ^ 1].answer for i in range(8)]
            self.assertEqual(results(swapped, domain)["scores"], [4, 0, 0, 0, 2, 0, 2])
            guess = [group[i | 1].answer for i in range(8)]
            self.assertEqual(results(guess, domain)["scores"], [4, 2, 0, 1, 0, 0, 2])
            self.assertEqual(results([""] * 8, domain)["scores"], [0] * 7)
            self.assertEqual(results([""] * 8, domain)["constant"], 0)
            self.assertEqual(results(["Same"] * 8, domain)["constant"], 1)
            self.assertEqual(results(guess, domain)["constant"], 0)
        self.assertEqual(rep.retained({0, 1, 3}, {1, 2, 3}, {0, 1, 4}), [3, 2, 1, 1, 1])

    def test_bootstrap_keeps_switches_together(self):
        panel = {
            "base": [0] * 16,
            "layers": {
                "0": [[2] * 16, [1] * 16, [3] * 16],
                "1": [[4] * 16, [2] * 16, [4] * 16],
            },
        }
        self.assertEqual(rep.estimate(panel, ([0], [1]), 100), (1, 0, 1, 1, 1))
