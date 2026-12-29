"""Independently solve and perturb the distinct-letter control."""

import re
from unittest import TestCase
from unittest.mock import patch

import rule_letter_roles as l


class Letters(TestCase):
    def test_exclude_training_prompts_in_nested_lessons(self):
        with (
            patch.object(l.h.repeat, "tokenize", return_value={}),
            patch.object(l, "validate", return_value={"example": [10, 20]}),
            patch.object(l, "read", return_value={"ids": [[9]]}),
            patch.object(
                l.h.fit.lessons,
                "checked",
                return_value=[[[([1], [2])], [([10, 20], [7])]]],
            ),
        ):
            self.assertRaisesRegex(ValueError, "Overlap", l.prepare)

    def test_independent_key_and_order(self):
        samples = l.cases()
        self.assertEqual(len({q.prompt for q in samples}), 128)
        self.assertEqual(l.digest(samples), l.TASKS)
        self.assertEqual(len(set(sum(l.families(), ()))), 48)
        for k, q in zip(l.layout(), samples, strict=True):
            pieces = re.findall(
                r"My (head|tail|middle) is the (\w+) letter of ([a-z]{4})\.", q.prompt
            )
            positions = {"first": 0, "second": 1, "third": 2, "last": 3}
            self.assertEqual(len(set("".join(v for _, _, v in pieces))), 12)
            letters = {role: word[positions[order]] for role, order, word in pieces}
            self.assertEqual(
                q.answer, letters["head"] + letters["middle"] + letters["tail"]
            )
            i, order, a, b = k
            partner = l.question(i, order, a, 3 - b)
            self.assertEqual(
                sum(
                    x != y
                    for x, y in zip(
                        q.prompt.split(), partner.prompt.split(), strict=True
                    )
                ),
                1,
            )
            self.assertNotEqual(partner.answer[1], q.answer[1])
            self.assertEqual(partner.answer[::2], q.answer[::2])
            self.assertEqual(
                q.answer,
                l.question(i, l.ORDERS[1 - l.ORDERS.index(order)], a, b).answer,
            )

    def test_switch_requires_all_letters(self):
        scores = {k: l.question(*k).answer for k in l.layout()}
        order = l.ORDERS[0]
        self.assertEqual(len(l.full(scores)), 16)
        self.assertEqual(len(l.hits(scores, order, "tail")), 32)
        k = (0, order, 2, 1)
        alt = l.question(0, order, 2, 2).answer
        self.assertEqual(l.origin(k, alt, "middle"), "opposite")
        self.assertEqual(l.origin(k, alt, "tail"), "right")
        self.assertEqual(l.origin(k, alt[::-1], "tail"), "elsewhere")
        self.assertEqual(l.origin(k, alt[0] + alt[2] + alt[1], "middle"), "other")
        self.assertEqual(l.origin(k, "", "tail"), "invalid")
        scores[k] = alt
        self.assertEqual(len(l.full(scores)), 15)
        for role in ("tail", "middle"):
            self.assertEqual(len(l.hits(scores, order, role)), 31)
            self.assertEqual(len(l.hits(scores, l.ORDERS[1], role)), 32)

    def test_atomic_marker_and_inputs(self):
        import campaign

        todo = list(campaign.sequence_jobs())
        novel = list(l.jobs())
        self.assertEqual(len(novel), 5)
        for job in novel:
            self.assertEqual(sum(x.marker == job.marker for x in todo), 1)
        for job in novel[2:]:
            self.assertIn(novel[1].marker, job.requires)
        self.assertRaises(ValueError, l.validate, {"ids": [], "digest": "other"})
