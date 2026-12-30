from unittest import TestCase

import rule_vote_port as port
import rule_vote_unseen as unseen


class Transfer(TestCase):
    def test_label_swaps_are_clustered_and_two_sided(self):
        self.assertEqual(unseen.paired(set(), set(range(36))), (1, 0, 23, 1.0))
        old = {36, 37}
        new = {0, 1}
        self.assertEqual(unseen.paired(old, new), (1, 1, 22, 1.0))
        self.assertEqual(unseen.paired(set(), {0, 36, 72}), (3, 0, 21, 0.25))
        self.assertEqual(unseen.paired({0, 36, 72}, set()), (0, 3, 21, 0.25))
        self.assertRaises(ValueError, unseen.paired, {864}, set())

    def test_physical_width_and_split(self):
        import rule_vote_port_inputs as inp

        batch = [(None, None, [712] * 6, 0), (None, None, [781] * 8, 0)]
        self.assertEqual(
            list(inp.offsets(batch))[1][0], 6 * 6144 * 4 + inp.f.CAPTURE.size
        )
        self.assertEqual(
            list(inp.large.offsets(batch))[1][0], 6 * 7680 * 4 + inp.f.CAPTURE.size
        )
        names = inp.sources()
        self.assertIn("6144", names["features"])
        self.assertNotIn("7680", names["features"])
        self.assertIn("ffn_swiglu-23", names["features"])
        self.assertNotEqual(inp.ADAPTER, inp.v.ADAPTER)
        self.assertNotEqual(inp.BASE, inp.v.BASE)

    def test_frozen_direction(self):
        self.assertEqual(
            port.directions(5, 7), [(5, True), (-5, True), (5, False), (7, True)]
        )

    def test_separate_rollbacks_and_costs(self):
        import campaign
        import rule_anchor_trial as t
        import rule_vote_port_eval as ev

        jobs = list(campaign.plan())
        listed = {j.key: j for j in jobs}
        self.assertEqual(len(listed), len(jobs))
        self.assertEqual(t.family(port.PARENT)[0], t.compact)
        for x in (*port.ARMS, port.reset):
            self.assertEqual(t.family(x)[0], port)
            for panel in t.live.PANELS:
                self.assertIn(
                    t.marker(port.PARENT, panel), listed[t.job(x, panel).key].requires
                )
                self.assertNotEqual(
                    t.marker(x, panel), t.marker(port.study.reset, panel)
                )
        for panel in ev.PANELS:
            tests = list(ev.jobs(panel))
            self.assertEqual(len(tests), 6)
            self.assertEqual(tests[-1].marker, ev.marker(port.reset, panel))
            for j in tests:
                self.assertEqual(listed[j.key], j)
                self.assertIn(port.DONE, j.requires)
            self.assertTrue(all(j.marker in tests[-1].requires for j in tests[:-1]))
