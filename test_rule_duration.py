import unittest

import campaign
import rule_duration as u


class Duration(unittest.TestCase):
    def test_same_work_is_cut_and_swapped_at_equal_length(self):
        direct = [[7], [8]]
        examples = [([1, 34], "Ann"), ([3, 34], "Bob")]
        work = [[4, 5, 6, 7, 8, 9], [11, 12, 13, 14, 15]]
        groups = u.assemble(direct, examples, work)
        end = u.d.reserve.END
        self.assertEqual(groups["short"][0], ([7], "Ann"))
        self.assertEqual(groups["empty"][0], ([1, 34] + end, "Ann"))
        self.assertEqual(groups["own4"][0], ([1, 34, 4, 5, 6, 7] + end, "Ann"))
        self.assertEqual(groups["own128"][0], ([1, 34, 4, 5, 6, 7, 8] + end, "Ann"))
        self.assertEqual(groups["swap16"][1], ([3, 34, 4, 5, 6, 7, 8] + end, "Bob"))
        self.assertEqual(groups["swap4"][0], ([1, 34, 11, 12, 13, 14] + end, "Ann"))
        self.assertEqual(
            u.assemble(direct, examples, [[], work[1]])["own16"], groups["empty"]
        )
        for bad in ([35], [2], [7] * 129):
            self.assertRaises(ValueError, u.assemble, direct, examples, [bad, work[1]])

    def test_no_closed_work_or_broken_drafts(self):
        class Reader:
            slots = 12

            def complete(self, ids, n, cache_prompt=True):
                return [
                    {
                        "tokens": self.tokens,
                        "truncated": False,
                        "tokens_predicted": len(self.tokens),
                        "stop_type": "eos",
                    }
                ]

        reader = Reader()
        reader.tokens = [7, 35, 10, 2]
        self.assertEqual(u.collect(reader, [([34], "Ann")]), [[7]])
        reader.tokens = [7, 9]
        self.assertRaises(ValueError, u.collect, reader, [([34], "Ann")])

    def test_durations_follow_long_baseline(self):
        jobs = list(campaign.plan())
        for panel in u.PANELS:
            test = u.job(panel)
            self.assertEqual(jobs.count(test), 1)
            self.assertLess(jobs.index(u.d.job(panel)), jobs.index(test))
            self.assertIn(u.d.marker(panel), test.requires)
