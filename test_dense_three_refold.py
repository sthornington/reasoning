"""Regression, trace matching, deployment controls and strict tool replay."""

import random
from unittest import TestCase

import dense_three_refold as fit
import dense_three_refold_trial as trial
import dense_three_space_audit as audit


class RefitTests(TestCase):
    def test_samples_are_stratified_and_final_is_separate(self):
        r = random.Random(214)
        for n in (7, 28, 129, 310):
            ids = fit.trace.samples(n, r)
            self.assertEqual(sorted(set(ids)), ids)
            self.assertEqual(len(ids), 6)
            for i, j in enumerate(ids):
                self.assertIn(j, range(i * (n - 1) // 6, (i + 1) * (n - 1) // 6))
        self.assertRaises(ValueError, fit.trace.samples, 6, r)
        self.assertIn("bridge.sample[6]=n-1", fit.trace.program())

    def test_reserved_contexts(self):
        train, short, tools = fit.split()
        self.assertEqual(sorted([*train, *short, *tools]), list(range(1872)))
        self.assertEqual(list(short), list(range(672, 1056)))
        self.assertEqual(list(tools), list(range(1812, 1872)))

    def test_endpoint_capture_validation(self):
        import numpy as np

        rng = np.random.default_rng(335)
        x = rng.normal(size=(60, 4, 7, 16)).astype("f4")
        y = x.astype("f2")
        fit.check_endpoints(y, x[:, :, -1])
        y[32, 3, -1, 3] += 1
        self.assertRaises(ValueError, fit.check_endpoints, y, x[:, :, -1])

    def test_ridge_matches_augmented_least_squares(self):
        import numpy as np

        rng = np.random.default_rng(33)
        x = rng.normal(size=(16, 6))
        x[:, 5] = x[:, 3]
        y = rng.normal(size=(16, 5))
        scale = np.sqrt(fit.RIDGE * (x**2).sum() / 6)
        expect = np.linalg.lstsq(
            np.vstack((x, np.eye(6) * scale)),
            np.vstack((y, np.zeros((6, 5)))),
            rcond=None,
        )[0]
        answer = fit.correction(x, y)
        np.testing.assert_allclose(answer, expect.T, rtol=1e-5, atol=1e-7)
        self.assertTrue(answer.flags.c_contiguous)
        self.assertRaises(ValueError, fit.correction, x * 0, y)

    def test_missing_prefix_signal(self):
        import numpy as np

        x = np.tile(np.eye(2), (10, 1, 1))
        target = x @ np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
        train = np.arange(8)
        held = [np.arange(8, 10)]

        def err(arm):
            w = fit.correction(fit.rows(x, train, arm), fit.rows(target, train, arm))
            return fit.errors(x, target, held, w)

        self.assertEqual(err(fit.END)[1], 1.0)
        self.assertLess(err(fit.ALL)[1], 0.01)
        self.assertLess(err(fit.ALL)[0], 0.01)

    def test_compact_restore_is_distinct_from_intact(self):
        self.assertEqual(trial.marker(fit.BASE), trial.prior.marker(fit.g.SELECTED))
        self.assertNotEqual(trial.marker(fit.RESET), trial.prior.marker(fit.g.RESET))
        self.assertEqual(trial.stage().g, fit)
        self.assertEqual(trial.prior.g, fit.g)
        tasks = list(trial.jobs())
        self.assertEqual(len({job.key for job in tasks}), 3)
        self.assertIn(tasks[1].marker, tasks[-1].requires)

    def test_audit_requires_exact_source_and_decoding(self):
        labels = {"web": 1488, "facts": 19267}
        text = "  WEB 1900"
        tokens = (1032, 1488, 34112, 2)
        for seq, reply in [(tokens, text), (tokens[1:], text.strip())]:
            self.assertEqual(audit.source_token("web", seq, reply, labels), 1488)
        for seq, reply in [
            (tokens, "WEB 1900"),
            (tokens[:-1], text),
            ((1032, 19267, 2), text),
            ((0, 1488, 2), text),
        ]:
            self.assertRaises(ValueError, audit.source_token, "web", seq, reply, labels)
        self.assertEqual(audit.source_token("cutoff", tokens, "", labels), 1032)

    def test_only_search_interventions_have_a_separate_validator(self):
        for family, (driver, arms) in audit.FAMILIES.items():
            old, new = list(driver.jobs()), list(audit.jobs(family))
            self.assertEqual([j.marker for j in new], [j.marker for j in old])
            changed = {
                j.marker
                for i, j in zip(old, new, strict=True)
                if i.command != j.command
            }
            self.assertEqual(changed, {driver.sessions().marker(a) for a in arms})
            self.assertIs(audit.stage(family, "joint"), driver.sessions())
            self.assertIsNot(audit.stage(family, arms[0]).s, driver.sessions().s)
