"""Balance role exposure without changing family membership or training count."""

import unittest
from collections import Counter

import campaign
import rule_balance as b

r = b.r


class Balance(unittest.TestCase):
    def test_exact_exposure_and_label_assignment(self):
        train = r.panels()["train"][:24]
        pairs = [
            [(q.uid, q.prompt, q.answer) for q in train[i : i + 2]]
            for i in range(0, len(train), 2)
            if i != 8
        ]
        for balanced in (True, False):
            epochs = b.curriculum(pairs, balanced)
            self.assertEqual(epochs, b.curriculum(pairs, balanced))
            self.assertEqual(len(epochs), 6)
            for original, *changed in zip(pairs, *epochs, strict=True):
                if "-riddle-" in original[0][0]:
                    self.assertTrue(all(pair == original for pair in changed))
                    continue
                targets = Counter()
                first = set()
                for pair in changed:
                    first.add(pair[0][1])
                    for (uid, prompt, target), (uid0, previous, _) in zip(
                        pair, original, strict=True
                    ):
                        self.assertEqual(uid, uid0)
                        self.assertEqual(
                            set(b.names.roles(prompt)), set(b.names.roles(previous))
                        )
                        self.assertEqual(b.names.solve(prompt), target)
                        targets[target] += 1
                self.assertEqual(len(first), 6)
                self.assertEqual(
                    sorted(targets.values()), [3] * 4 if balanced else [1, 1, 5, 5]
                )
        invalid = [[(q.uid, q.prompt, q.answer) for q in r.panels()["eval"][:2]]]
        self.assertRaises(ValueError, b.curriculum, invalid, True)

    def test_same_mapping_across_opposite_clues(self):
        q = r.panels()["train"][:4]
        pairs = [[(k.uid, k.prompt, k.answer) for k in q[i : i + 2]] for i in (0, 2)]
        for first, second in b.curriculum(pairs, True):
            self.assertEqual(first[0][2], second[1][2])
            self.assertEqual(first[1][2], second[0][2])
            self.assertEqual(b.names.roles(first[0][1]), b.names.roles(second[0][1]))

    def test_blind_fit_and_evaluation_order(self):
        jobs = list(campaign.plan())
        models = list(r.BALANCE)
        last_fit = max(jobs.index(b.names.split.f.job(k)) for k in models)
        for k in models:
            fit = b.names.split.f.job(k)
            self.assertNotIn(r.marker("teacher"), fit.requires)
            self.assertIn(r.marker("teacher", "train"), fit.requires)
            matches = [t for t in jobs if t.key.endswith("-" + k)]
            extra = [j for j in matches if j.key.startswith("rule-transfer-fresh-")]
            self.assertEqual(len(extra), int(k == "rule-balanced"))
            self.assertEqual(len(matches), 10 + len(extra))
            for j in extra:
                self.assertIn(fit.marker, j.requires)
                self.assertGreater(jobs.index(j), last_fit)
            self.assertEqual(matches[0], fit)
            self.assertGreater(jobs.index(matches[1]), last_fit)
            self.assertIn(fit.marker, matches[1].requires)
            self.assertIn(matches[1].marker, matches[2].requires)
