import unittest
from itertools import chain
from unittest.mock import patch

import dense_clutter_check as check

f = check.fit
cap = f.cap
cases = cap.cases


class MatchedContexts(unittest.TestCase):
    def test_unchanged_answers_and_exhibits(self):
        xs = cases.training()
        self.assertEqual(len(xs), 480)
        originals = xs[:160]
        for i, q in enumerate(originals):
            rows = [xs[j * 160 + i] for j in range(3)]
            self.assertEqual([r["form"] for r in rows], list(cases.FORMS))
            for r in rows[1:]:
                self.assertEqual(q["gold"], r["gold"])
                self.assertEqual(q["user"].splitlines()[1:], r["user"].splitlines()[3:])
                self.assertEqual(
                    r["user"].splitlines()[1:3],
                    xs[160 * cases.FORMS.index(r["form"]) + 20 * q["identity"]][
                        "user"
                    ].splitlines()[1:3],
                )
        self.assertEqual({q["identity"] for q in originals}, set(range(8)))

    def test_token_count_and_word_replacements(self):
        def seq(inner):
            return [1, 17, *inner, 34, 35, 6566, 1058]

        clean, a, b = seq([]), seq([4, 5, 6, 7] * 2), seq([8, 9, 10, 11] * 2)
        self.assertEqual(len(cases.check_tokens(clean, a, b)), 8)
        with self.assertRaises(ValueError):
            cases.check_tokens(clean, a, b[:-1])
        b[2] = a[2]
        with self.assertRaises(ValueError):
            cases.check_tokens(clean, a, b)

    def test_replay_rejects_changed_measurement(self):
        obs = [[i, 0, i, 0, 1] for i in range(cap.N)]
        for j, i in enumerate(cap.REPLAY, cap.N - len(cap.REPLAY)):
            obs[j][2:] = obs[i][2:]
        cap.repeat(obs)
        obs[-1][-1] = 2
        with self.assertRaisesRegex(ValueError, "logits"):
            cap.repeat(obs)

    def test_targets_sign_size_and_control(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Numerical controls run in offline study image")
        clean = [3.0, -1.0, 5.0, -6.0]
        noisy = [2.0, 2.0, 4.0, 4.0]
        labels = [1, -1, 1, -1]
        shifts = f.targets(clean, noisy, labels)
        self.assertEqual(shifts.shape, (4, 4, 2))
        np.testing.assert_allclose(shifts.sum(axis=2), 0)
        target = np.array(noisy)[:, None] + 2 * shifts[:, :, 0]
        np.testing.assert_allclose(target[:, 0], clean)
        np.testing.assert_allclose(
            target[:, 1] - noisy, np.mean(np.subtract(clean, noisy))
        )
        np.testing.assert_allclose(target[:, 2], [-1.0, 3.0, -6.0, 5.0])
        np.testing.assert_allclose(target[:, 3], [3.0, -3.0, 3.0, -3.0])
        with self.assertRaises(ValueError):
            f.targets(clean, noisy, [1, -1, 1, 1])

    def test_new_exhibit_group_requires_all_eight(self):
        qs = list(check.cases())
        self.assertEqual(len(qs), 288)
        self.assertTrue(
            {q["user"] for q in qs}.isdisjoint({q["user"] for q in cases.training()})
        )
        rows = [
            [q["gold"] + " " + q["card"] + f" {q['value'] / 10:.1f}", 10, True]
            for q in qs
        ]
        self.assertEqual(len(check.assess(rows, 24)["groups"]), 12)
        rows[1][0] = ""
        scores = check.assess(rows, 24)
        self.assertEqual(len(scores["groups"]), 11)
        self.assertEqual(len(scores["cards"]["solved"]), 95)
        self.assertEqual(len(scores["shipping"]["solved"]), 96)
        with self.assertRaises(ValueError):
            check.assess(rows[:-1], 24)

    def test_digit_and_overlap_guards(self):
        self.assertEqual(check.changed([1, 2], [1, 3]), 1)
        with self.assertRaises(ValueError):
            check.changed([1, 2], [1, 2])
        with self.assertRaises(ValueError):
            check.changed([1, 2], [2, 1])
        with (
            patch.object(cases, "checked", return_value=[[0]]),
            self.assertRaisesRegex(ValueError, "overlap"),
        ):
            check.validate([[i] for i in range(288)])

    def test_physical_layout_and_rollback_dependencies(self):
        trial = check.trial
        panels = (*trial.t.PANELS, trial.PLAY)
        jobs = list(
            chain(cap.jobs(), f.jobs(), check.jobs(), *(trial.jobs(p) for p in panels))
        )
        self.assertEqual(len(jobs), 50)
        needs = {w.marker: w.requires for w in jobs}
        self.assertEqual(len(needs), len(jobs))
        self.assertEqual(len({w.key for w in jobs}), len(jobs))
        for k in f.FILES:
            study = trial.stage(k)
            self.assertIs(study.action, cap.models(k)[2])
            self.assertIs(study.stages()[1].base, cap.models(k)[3].base)
            for p in panels:
                marker = study.marker(k, f.RESET, p)
                for arm in f.RULES:
                    self.assertIn(study.marker(k, arm, p), needs[marker])
            marker = check.stage().marker(f"{k}-{f.RESET}")
            for arm in check.RULES[:-1]:
                self.assertIn(check.stage().marker(f"{k}-{arm}"), needs[marker])


class AggregateTests(unittest.TestCase):
    def test_interval_resamples_entire_exhibits(self):
        import dense_clutter_report as report

        hit = {(j, i) for j in range(12) for i in range(2)}
        self.assertEqual(report.interval(set(), hit, 12), "24 to 24")
        self.assertEqual(report.interval(hit, set(), 12), "-24 to -24")
        self.assertEqual(report.interval(hit, hit, 12), "0 to 0")

    def test_margins_can_differ_from_vocabulary_winner(self):
        import dense_clutter_report as report

        records = [[0, 0, 0, 0, 8, 0, 0, 0, 2.0, 1.0]] * 480
        obs, _ = report.observations(
            "mock", {"records": records, "tokens": [2, 3]}, [1] * 160
        )
        self.assertEqual(len(obs), 3)
        self.assertEqual(
            [v.strip() for v in obs[1].split("|") if v.strip()],
            ["mock", "cards", "160", "0", "0", "160", "0.000", "0"],
        )


class TokenContractTest(unittest.TestCase):
    def test_native_prefix_label_pairs(self):
        questions = list(check.cases())
        data = [[1, i, 3] for i in range(len(questions))]
        with (
            patch.object(check.n.c, "load", return_value=data),
            patch.object(check, "cfg", return_value={}),
            patch.object(check, "validate", return_value=data),
        ):
            tagged = check.checked()
        for q, (prefix, label), seq in zip(questions, tagged, data, strict=True):
            self.assertEqual(prefix, seq)
            self.assertEqual(label, check.n.m.cases.WORDS[q["gold"]][0])


class ControlRoutingTests(unittest.TestCase):
    def test_only_short_teacher_target_switches_validator(self):
        import dense_clutter_control as control

        for panel in (*check.t.PANELS, control.PLAY):
            for a, b in zip(check.trial.jobs(panel), control.jobs(panel), strict=True):
                self.assertEqual(
                    (a.marker, a.key, a.requires), (b.marker, b.key, b.requires)
                )
                if panel == check.t.BOUND and a.command[-2] == f.TEACHER:
                    self.assertEqual(b.command[-4], control.SCRIPT)
                    self.assertEqual(a.command[-3:], b.command[-3:])
                else:
                    self.assertEqual(a.command, b.command)

    def test_teacher_reference_is_separate(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import dense_clutter_control as control

        k = f.FILES[0]
        evaluator = SimpleNamespace()
        probe = SimpleNamespace(
            layout=lambda k, arm, panel: ({"rule": arm}, ("file",)),
            stages=lambda: (evaluator, None),
        )
        isolated = Mock()
        isolated.stage.return_value = probe
        control.stage.cache_clear()
        try:
            with patch.object(control.source.parent, "isolated", return_value=isolated):
                stage = control.stage(k)
                self.assertIs(stage.layout, evaluator.layout)
                for arm in f.ARMS:
                    cfg, files = stage.layout(k, arm, control.t.BOUND)
                    self.assertEqual(files, ("file",))
                    self.assertNotEqual(cfg["rule"], control.t.b.TEACHER)
                    self.assertEqual("control" in cfg, arm == f.TEACHER)
                    self.assertEqual(
                        stage.layout(k, arm, control.t.TRANSFER)[0], {"rule": arm}
                    )
        finally:
            control.stage.cache_clear()
