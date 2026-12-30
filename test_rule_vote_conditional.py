import unittest

import rule_vote_conditional as c
import rule_vote_wait as wait


class ConditionalTests(unittest.TestCase):
    def test_repeated_verdict_counts_the_response_once(self):
        import rule_vote_project_report as r

        yes, no = r.h.v.YES, r.h.v.NO
        self.assertEqual(
            r.repeated_verdicts(
                [
                    (ids, "", [])
                    for ids in ([yes, 2], [no, yes, no], [3, no], [no, 1, no])
                ]
            ),
            {1, 3},
        )

    def test_minimum_norm_and_matched_control(self):
        import numpy as np

        rng = np.random.default_rng(23)
        complete = rng.normal(size=(27, 100))
        pending = rng.normal(size=(12, 100))
        prior = rng.normal(size=(100, 2))
        results = c.constrain(complete, pending, prior)
        self.assertEqual(tuple(results), c.MODES)
        for rows in results.values():
            np.testing.assert_allclose(complete @ rows, complete @ prior, atol=1e-9)
        partial, both, control = results.values()
        np.testing.assert_array_equal(partial[:, 0], prior[:, 0])
        np.testing.assert_array_equal(partial[:, 1], both[:, 1])
        np.testing.assert_allclose(pending @ both, 0, atol=1e-9)
        new = both - prior
        random = control - prior
        np.testing.assert_allclose(random.T @ random, new.T @ new, atol=1e-10)
        self.assertGreater(np.linalg.norm(pending @ control), 1.0)
        states = np.vstack((complete, pending))
        target = np.vstack((np.zeros((27, 2)), -pending @ prior))
        np.testing.assert_allclose(
            new, np.linalg.lstsq(states, target, rcond=None)[0], atol=1e-10
        )
        self.assertRaises(ValueError, c.constrain, complete, complete[:4], prior)
        self.assertRaises(ValueError, c.constrain, complete, pending, np.ones((100, 3)))

    def test_prefixes_split_by_station_without_future_measurements(self):
        data = wait.prompts()
        self.assertEqual(len(data), 216)
        for start in (0, 108):
            batch = data[start : start + 108]
            self.assertEqual(len({i for i, *_ in batch}), 12)
            self.assertEqual(sum(action == "FACT" for _, action, _, _ in batch), 36)
            for index, action, _, prompt in batch:
                self.assertEqual(start == 0, index < 12)
                self.assertNotIn("Archive ", prompt)
                self.assertNotIn("Action WEB ", prompt)
                self.assertEqual(prompt.count("Station "), 1 if action == "FACT" else 2)
                self.assertEqual(
                    "Action FACT " in prompt, action == "WEB" and not index % 2
                )

    def test_registration_and_restore(self):
        import campaign
        import rule_anchor_trial as a
        import rule_vote_product_trial as t

        self.assertEqual(c.ROOT, wait.ROOT / "edits")
        plan = list(campaign.plan())
        by_key = {j.key: j for j in plan}
        self.assertEqual(len(by_key), len(plan))
        for j in (*wait.jobs(), *c.early_jobs(), *c.extra_jobs()):
            self.assertEqual(j, by_key[j.key])
        for s in c.STUDIES:
            self.assertIn(s.reset, a.PACKED_RESETS)
            for k in s.ARMS:
                self.assertEqual(a.family(k), (s, s.reset))
                self.assertEqual(s.path(k), s.original.path(s.plain))
                self.assertNotEqual(s.model(k), s.original.model(s.plain))
                for panel in a.PANELS:
                    self.assertIn(a.job(k, panel).key, by_key)
                for panel in t.PANELS:
                    self.assertEqual(
                        t.reference(s, panel), t.reference(s.original, panel)
                    )
                    self.assertIn(c.DONE, t.job(s, k, panel).requires)
                    self.assertIn(
                        t.marker(s, k, panel), t.job(s, s.reset, panel).requires
                    )
