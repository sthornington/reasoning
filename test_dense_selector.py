import unittest
from copy import deepcopy

import dense_selector_probe as probe

trial, cases = probe.trial, probe.cases


class EvidenceSwitch(unittest.TestCase):
    def test_only_the_month_changes(self):
        examples = list(cases.cases())
        self.assertEqual(len({v["user"] for v in examples}), cases.N)
        for j, q in enumerate(examples):
            b = examples[j ^ 1]
            changes = sum(a != b for a, b in zip(q["user"], b["user"], strict=True))
            self.assertEqual(changes, 1)
            self.assertEqual(q["gold"] == b["gold"], q["left"] == q["right"])
            self.assertEqual(q["gold"], examples[j ^ 17]["gold"])
            self.assertEqual(q["value"], examples[j ^ 17]["value"])
            self.assertEqual(q["gold"], examples[j ^ (4 if q["early"] else 8)]["gold"])
            self.assertNotEqual(q["gold"], examples[j ^ 2]["gold"])

    def test_full_answers_and_positional_shortcut(self):
        answers, first = [], []
        for q in cases.cases():
            answers.append([f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 10, True])
            choice = "YES" if (q["left"] > 0) == q["above"] else "NO"
            value = q["value"] - q["step"] + q["left"]
            first.append([f"{choice} {q['card']} {value / 10:.1f}", 10, True])
        perfect, shortcut = [cases.assess(rows, 24) for rows in (answers, first)]
        self.assertEqual(len(perfect["conflict"]), 96)
        self.assertEqual(len(perfect["stable"]), 192)
        self.assertEqual(len(perfect["groups"]), 12)
        self.assertFalse(shortcut["conflict"])
        self.assertEqual(len(shortcut["agreement"]), 96)
        answers[-1] = ["", 24, False]
        changed = cases.assess(answers, 24)
        self.assertEqual(len(changed["solved"]), 383)
        self.assertEqual(len(changed["agreement"]), 95)
        self.assertEqual(len(changed["groups"]), 11)

    def test_readouts_use_predictions(self):
        labels = probe.labels()[cases.HALF :]
        correct, counts = probe.summarize(labels)
        self.assertEqual(correct, [384] * 6)
        self.assertEqual(counts, [(384, 96, 96)] * 3)
        wrong = deepcopy(labels)
        for row in wrong:
            row[2] *= -1
            row[3] = 0
        _, out = probe.summarize(wrong)
        self.assertEqual(out, [(384, 96, 96), (0, 0, 0), (192, 0, 96)])
        with self.assertRaises(ValueError):
            probe.summarize(wrong[:-1])

    def test_one_digit_contract(self):
        # Character positions form an independent fixed-length tokenizer.
        texts = [v["user"] for v in cases.cases()]
        data = [list(map(ord, s)) for s in texts]
        cases.validate(data)
        data[1][0] = 0
        with self.assertRaises(ValueError):
            cases.validate(data)

    def test_interventions_and_order(self):
        jobs = list(probe.jobs())
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({w.marker for w in jobs}), 12)
        self.assertEqual(len({w.key for w in jobs}), 12)
        for k in trial.FILES:
            stage = trial.capture().stage(k)
            self.assertIn("n==792", stage.RUN)
            self.assertNotEqual(stage.marker(k), trial.cap.stage(k).marker(k))
            self.assertEqual(stage.N, 792)
        self.assertEqual(jobs[-1].marker, trial.stage().marker(trial.TEACHER))

    def test_unseen_labels_do_not_enter_fit(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run numerical checks in the offline study image")
        rng = np.random.default_rng(87)
        x = rng.normal(size=(24, 10))
        y = rng.choice([-1, 1], size=(24, 6))
        train = np.arange(len(x)) < 12
        before = probe.fit(x, y, train, ~train)
        y[~train] *= -1
        np.testing.assert_array_equal(before, probe.fit(x, y, train, ~train))
        with self.assertRaises(ValueError):
            probe.fit(x, y, train, train)
