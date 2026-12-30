from unittest import TestCase
from unittest.mock import Mock, patch

import rule_pair_audit as audit


class Audit(TestCase):
    def test_all_executed_requests_include_previous_mistakes(self):
        panels = [([{"uid": j}], None, None) for j in range(2)]
        steps = [["web", "wrong", 3], ["web", "wrong", 3], ["cutoff", "", 24]]
        doc = {
            k: {"rows": [{"uid": j, "actions": steps}]}
            for j, k in enumerate(("first", "second"))
        }

        def render(q, history, *args):
            return q["uid"], len(history)

        with (
            patch.object(audit.e, "score"),
            patch.object(audit.pairs.g.t.task, "render", render),
            patch.object(audit.pairs.g, "render", render),
        ):
            self.assertEqual(
                list(audit.prompts(panels, doc, 24)),
                [(i, (j, i)) for j in range(2) for i in range(3)],
            )
            doc["second"]["rows"][0]["uid"] = 0
            with self.assertRaises(ValueError):
                list(audit.prompts(panels, doc, 24))

    def test_target_equality_normalizes_measurements(self):
        tok = Mock()
        tok.decode.side_effect = [
            " FACT card",
            " WEB month",
            " NO 003 7.0",
            " NO 003 7",
        ]
        seen, answers = audit.lesson_sets(tok, [([([0], [4, 2])] * 4, [([1], [7, 2])])])
        self.assertEqual(seen, {(0,), (1,)})
        self.assertEqual(answers["answer"], {("NO", "003", 7.0)})
        self.assertEqual(answers["facts"], {"card"})
        self.assertEqual(answers["web"], {"month"})
