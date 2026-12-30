import unittest

import dense_opening_length as m


class TestEqualWork(unittest.TestCase):
    def test_mask(self):
        code = m.source()
        self.assertIn("position>=cap", code)
        self.assertIn("next(-1,0)", code)
        self.assertIn("next(i-lanes,t)", code)
        self.assertIn("i!=eos && i!=boundary[0]", code)
        self.assertIn("check_length();", code)

    def test_length(self):
        seq = [["", 745, False, "limit"]] * 224
        m.fixed(seq)
        for record in (
            ["", 744, False, "limit"],
            ["", 768, False, "closed"],
            ["", 769, False, "limit"],
        ):
            with self.assertRaisesRegex(ValueError, "Unequal"):
                m.fixed([record, *seq[1:]])

    def test_schedule(self):
        build, replay, *conditions = list(m.jobs())
        self.assertEqual(len(conditions), 3)
        for job in conditions:
            self.assertIn(build.marker, job.requires)
            self.assertIn(replay.marker, job.requires)
            self.assertIn(m.n.marker(m.m.FULL), job.requires)
