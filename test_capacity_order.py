"""Matched name, display order and missing-card controls."""

import unittest

import campaign
import capacity_order as o


def trial(reply):
    prompts = []
    responses = []
    for i, missing in enumerate(o.g.book.TOPICS):
        names = tuple(o.g.book.TOPICS[(i + j) % 12] for j in (1, 2))
        for above in (False, True):
            for order in (names, names[::-1]):
                for target in (*names, missing):
                    key = (missing, above, target, order)
                    prompts.append((key, None))
                    responses.append([reply(missing, target, order), 8, True])
    return o.counts(o.outcomes(prompts, responses))


class Order(unittest.TestCase):
    def test_true_switch_and_strict_spelling_are_separate(self):
        for separator in (" ", ""):
            out = trial(
                lambda absent, key, order, sep=separator: (
                    "FACT " + key
                    if key == absent
                    else "WEB" + sep + o.g.book.MONTHS[key]
                )
            )
            self.assertEqual(out["database"], 48)
            self.assertEqual(out["strict"], 96 if separator else 0)
            self.assertEqual(out["whole"], 12)
            self.assertEqual(out["both"], 48)
            self.assertEqual(out["follows"], 48)
            self.assertEqual(out["distracted"], 0)

    def test_copying_does_not_pass_selection(self):
        for index, label in enumerate(("first", "last")):
            out = trial(
                lambda absent, key, order, pos=index: (
                    "WEB " + o.g.book.MONTHS[order[pos]]
                )
            )
            self.assertEqual(out[label], 48)
            self.assertEqual(out["strict"], 48)
            self.assertEqual(out["database"], 0)
            self.assertEqual(out["both"], 0)
            self.assertEqual(out["whole"], 0)
            self.assertEqual(out["distracted"], 48)
        out = trial(lambda absent, key, order: "NO")
        self.assertEqual(out["other"], 48)
        self.assertEqual(out["strict"], 0)

    def test_order_jobs_follow_replays(self):
        plan = list(campaign.plan())
        for k, j in zip(o.FILES, o.jobs(o.FILES), strict=True):
            self.assertEqual(plan.count(j), 1)
            self.assertEqual(j.requires, (o.s.marker(k),))
            self.assertTrue(
                any(m.marker == o.s.marker(k) for m in plan[: plan.index(j)])
            )
