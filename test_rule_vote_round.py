import unittest

import numpy as np

import rule_vote_bits_replay as a
import rule_vote_bits_trial as t
import rule_vote_round as r
import rule_vote_scope as scope


class QuantizedSubspace(unittest.TestCase):
    def test_projected_moment_matches_truncated_SVD(self):
        x = np.random.default_rng(3623).normal(size=(50, 29))
        x += np.linspace(0, 3, x.shape[1])
        basis, fraction = r.directions(x)
        _, s, right = np.linalg.svd(x, full_matrices=False)
        expected = (s[: r.RANK, None] * right[: r.RANK]) / len(x) ** 0.5
        self.assertAlmostEqual(fraction, float((s[: r.RANK] ** 2).sum() / (s**2).sum()))
        np.testing.assert_allclose(basis @ basis.T, expected.T @ expected, atol=5e-6)
        self.assertRaises(ValueError, r.directions, np.zeros((18, 20)))

    def test_native_scores_require_same_rival_and_winner(self):
        ref = [2, 1, 4, 1]
        self.assertAlmostEqual(a.p.native.verify([[2, 1, 4, 0.999999]], [ref]), 1e-6)
        for changed in ([2, 1, 5, 1], [2, 1, 4, 1.1], [1, 2, 4, 1]):
            self.assertRaises(ValueError, a.p.native.verify, [changed], [ref])

    def test_scope_is_complete_and_closed(self):
        class Blank:
            def generate(self, prompts, budget):
                self.budget = budget
                return [("", 24, False) for _ in prompts]

        engine = Blank()
        doc = scope.generate(engine, "mock")
        self.assertEqual(engine.budget, 24)
        hits = scope.score(doc, "mock", "direct")
        self.assertTrue(all(not v for v in hits.values()))
        self.assertEqual(len(doc["rows"]), 224)
        self.assertEqual(len(doc["games"]), 24)
        self.assertEqual(scope.sensitivity(doc)[:3], [0, 112, 0])
        long = scope.generate(engine, "long", "deliberating")
        self.assertEqual(long["limit"], 768)
        self.assertEqual(engine.budget, 768)
        for a_ in long["rows"]:
            a_.update(done=True, pred="same")
        self.assertEqual(scope.sensitivity(long)[:3], [0, 0, 112])
        long["rows"][0]["pred"] = "different"
        self.assertEqual(scope.sensitivity(long)[:3], [1, 0, 111])
        doc["rows"][1]["length"] = 25
        self.assertRaises(ValueError, scope.score, doc, "mock", "direct")

    def test_jobs_and_replays(self):
        import campaign
        import rule_anchor_trial as trial
        import rule_vote_allowance as allowance

        jobs = list(campaign.plan())
        scheduled = {job.key: job for job in jobs}
        self.assertEqual(len(scheduled), len(jobs))
        for job in (
            *t.early_jobs(),
            *t.extra_jobs(),
            *scope.jobs(),
            *allowance.jobs(),
            *allowance.extra_jobs(),
        ):
            self.assertEqual(job, scheduled[job.key])
        self.assertEqual(t.files(r.reset), t.files(r.PARENT))
        self.assertEqual(trial.family(r.reset), (r, r.reset))
        for k in r.ARMS:
            self.assertIn(t.marker(r.PARENT), t.job(k).requires)
            self.assertIn(t.marker(k), t.job(r.reset).requires)
            self.assertEqual(t.files(k)[1], t.files(r.PARENT)[1])
            self.assertEqual(trial.family(k), (r, r.reset))
        for k, original in scope.RESTORE.items():
            self.assertEqual(scope.files(k), scope.files(original))
            self.assertLess(scope.ORDER.index(original), scope.ORDER.index(k))
        for old, new in zip(scope.ORDER, scope.ORDER[1:], strict=False):
            self.assertIn(scope.marker(old), scope.job(new).requires)
        for k in scope.LONG:
            self.assertNotEqual(scope.marker(k), scope.marker(k, "deliberating"))
            self.assertIn(scope.marker(k), scope.job(k, "deliberating").requires)
        self.assertIn(allowance.marker(t.v.PARENT), allowance.job(t.v.reset).requires)
        self.assertRaises(ValueError, t.marker, "invalid")

    def test_game_reacts_to_observations(self):
        guard = scope.guard

        class Play:
            def generate(self, requests, budget):
                return [(lookup.get(p, ""), 3, True) for p in requests]

        lookup = {}
        for buttons, mapping, target in guard.layouts():
            history = ""
            for b in buttons[:2]:
                lookup[guard.game_prompt(buttons, history, target)] = b
                history += f"Test {b} lit lamp {mapping[buttons.index(b)]}.\n"
            lookup[guard.game_prompt(buttons, history, target)] = "".join(
                buttons[mapping.index(x)] for x in target
            )
        doc = scope.generate(Play(), "probe")
        scores = scope.score(doc, "probe", "direct")
        self.assertEqual(len(scores["games"]), 24)
        self.assertEqual(len(scores["answers"]), 0)
