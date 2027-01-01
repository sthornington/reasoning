import unittest
from itertools import pairwise
from types import SimpleNamespace

import numpy as np

import dense_three_alphabet_report as r

t, f = r.study, r.fit


class AlphabetTests(unittest.TestCase):
    def test_equal_pair_effect_and_opposite(self):
        rng = np.random.default_rng(712)
        vocab = rng.normal(size=(7, 30))
        axes = f.axes(vocab)
        proj = rng.normal(size=(2, 30))
        arms = f.variants(proj, axes)
        desired = f.GAIN * np.array([[1, 1, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0, 0]])
        for arm, expected in (
            (f.ROUTE, desired),
            (f.SWAP, desired[::-1]),
            (f.BASE, desired * 0),
            (f.BOTH, (desired + desired[::-1]) / 2),
        ):
            w = arms[arm]
            self.assertEqual(w.nbytes, 4 * 30 * 4)
            np.testing.assert_allclose(w[:2], proj, atol=1e-6)
            np.testing.assert_allclose(w[2:] @ vocab.T, expected, atol=2e-5)
        with self.assertRaises(ValueError):
            f.axes(np.ones((7, 30)))

    def test_whole_scenarios_and_guard(self):
        rng = np.random.default_rng(802)
        x = rng.normal(0, 0.001, size=(4, 96, 24))
        word = np.arange(96) % 3 == 0
        folds = np.arange(96) % 4
        x[:, :, 0] += word
        x[:, :, 1] += ~word
        guard = np.eye(24)[4:9]
        x[:, :, 4] += 25 * word
        v = f.fit(x, guard, word)
        np.testing.assert_allclose(guard @ v.T, 0, atol=1e-6)
        self.assertEqual(f.held(x, guard, word, folds), [32, 64])
        with self.assertRaises(ValueError):
            f.fit(x, guard, word & False)

    def test_format_does_not_award_an_answer(self):
        w, l = SimpleNamespace(code="word"), SimpleNamespace(code="ba")
        self.assertEqual(
            r.names(
                [w, w, l, l, l],
                [
                    ([10, 2], " NO "),
                    ([15, 2], "A"),
                    ([2], ""),
                    ([15], "B"),
                    ([11, 2], "A"),
                ],
            ),
            (2, 1, 2),
        )
        self.assertEqual(
            r.retention({1, 2, 3}, {2, 4, 5}, {1, 2, 4, 6}), (3, 4, 2, 2, 1, 1)
        )

    def test_invalid_continuations_are_never_rescored(self):
        w = SimpleNamespace(code="word", answer="YES")
        l = SimpleNamespace(code="ba", answer="B")
        ids = f.boundary.LABELS
        raw = [
            ([ids["YES"], 9, 2], "YES extra"),
            ([ids["A"], 9], "A"),
            ([ids["NO"], 2], "NO"),
            ([ids["B"], 2], "B"),
        ]
        self.assertEqual(r.openings([w, l, l, l], raw), (2, 1, 1, 1))
        self.assertEqual(r.names([w, l, l, l], raw), (1, 1, 2))

    def test_deployments_and_queue(self):
        for c in t.cap.CUTS:
            jobs = list(t.jobs(c))
            self.assertEqual(len(jobs), 4)
            self.assertEqual(f.head(c, f.BASE), f.head(c, f.RESET))
            for prev, next_job in pairwise(jobs):
                self.assertIn(prev.marker, next_job.requires)
            z = list(r.tools.jobs(c))
            self.assertIn(jobs[-1].marker, z[0].requires)
            self.assertEqual(z[-1].marker, r.tools.marker(c))
            self.assertIn(t.runner.native(t.runner.LOGIC).BUILD, jobs[1].requires)
        self.assertEqual(len(set(r.milestones())), 10)

    def test_first_tool_action_only(self):
        doc = {
            "part": {
                "rows": [
                    {"actions": [[k], ["invalid"]]}
                    for k in ("invalid", "facts", "web", "web", "answer")
                ]
            }
        }
        self.assertEqual(r.actions(doc, ["part"]), [2, 1, 1, 1])

    def test_compiled_program_has_no_format_flag(self):
        for k in t.runner.KINDS:
            code = t.runner.program(k)
            self.assertEqual(code.count("route[j] +="), 1)
            self.assertEqual(code.count("scale*(b.route[0]"), 1)
            self.assertIn("if (b.initial)", code)
            self.assertIn("if(b.ng==5) b.value=float(b.selection(0));", code)

            def chooser(s):
                return s[s.index("int choose(") : s.index("int32_t ng=")]

            self.assertEqual(chooser(code), chooser(t.runner.base.program(k)))
