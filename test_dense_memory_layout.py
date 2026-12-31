import unittest

import dense_memory_layout as layout


class CrossWidth(unittest.TestCase):
    def test_recipients_are_separate(self):
        a, b = map(layout.stage, layout.FILES)
        self.assertNotEqual(a.EXE, b.EXE)
        self.assertNotEqual(a.EXE, layout.base.EXE)
        self.assertIsNot(a.setup, layout.base.setup)
        jobs = list(layout.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 6)
        for j, job in enumerate(jobs):
            self.assertIn(layout.base.marker(layout.base.PANELS[j // 2]), job.requires)
            if j > 1:
                self.assertIn(jobs[j - 2].marker, job.requires)

    def test_both_orders_and_losses(self):
        yes, no = layout.base.cases.n.YES, layout.base.cases.n.NO
        gold = [yes, no, yes, yes] * 96
        correct = [(k, 1 if k == yes else -1) for k in gold]
        neutral = [(yes, 1)] * 384
        one = {k: neutral for k in layout.base.RULES}
        one["values"] = correct
        out = layout.summarize([one, one], gold)
        self.assertEqual(out["values"][-1], "yes")
        other = {**one, "values": neutral}
        self.assertEqual(layout.summarize([one, other], gold)["values"][-1], "no")
        other["values"] = correct.copy()
        other["values"][2] = (42, 1)
        hit = layout.summarize([one, other], gold)["values"]
        self.assertEqual(hit[:2], [383, 1])
        self.assertEqual(hit[-1], "no")
