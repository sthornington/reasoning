import unittest
from collections import Counter
from unittest.mock import patch

import distractor_card as d


class ExtraCard(unittest.TestCase):
    def test_control(self):
        previous = d.h.questions()
        self.assertEqual(
            Counter(q["name"] for q in previous), Counter(map(d.other, previous))
        )
        for before, after in zip(previous, d.questions(), strict=True):
            name = d.other(before)
            self.assertNotEqual(before["month"], d.h.cards.MONTHS[name])
            self.assertEqual({**after, "q": before["q"]}, before)
            self.assertEqual(
                after["q"].splitlines(),
                [before["q"], d.e.source_text({}, "facts", name, d.h.cards)],
            )
        self.assertEqual(len(list(d.jobs())), len(d.FILES))

    def test_bad_requests(self):
        catalog = {m: {"magnitude": 7.0} for m in d.h.cards.MONTHS.values()}
        rows = []
        for q in d.questions():
            action = (
                ["web", d.h.cards.MONTHS[d.other(q)], 10]
                if q["need"] in ("both", "catalog")
                else ["facts", q["name"], 8]
            )
            rows.append({"uid": q["uid"], "actions": [action, ["invalid", "", 2]]})
        with patch.object(d.h, "read", return_value=catalog):
            part, wrong, unneeded = d.metrics(rows)
            self.assertEqual((wrong, unneeded), (48, 48))
            self.assertFalse(any(a[-1] for a in part.values()))
