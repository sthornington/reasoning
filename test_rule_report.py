"""Keep complete decision groups, losses and consistent mistakes distinct."""

import unittest

import rule_report as rep


class Report(unittest.TestCase):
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
