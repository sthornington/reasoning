"""Guard short-budget native references and action accounting."""

import unittest

import native_actions as a


class NativeActions(unittest.TestCase):
    def test_command_counts(self):
        qs = a.g.panel()
        ref = {"minimal": {1, 3}, "reading": {1}}
        trial = {"minimal": {2, 3}, "reading": {4, 5}}
        rows = [
            {
                "uid": q["uid"],
                "actions": [["web", "a", 5], ["web", "a", 6], ["answer", "", 6]],
            }
            for q in qs
        ]
        rows[0]["actions"] = [["invalid", "", 5]]
        rows[1]["actions"] = [["cutoff", "", 24]]
        self.assertEqual(
            a.stats("independent", trial, rows, ref),
            [144, 0, 142, 0, 1, 1, 142, 2, 1, 1, 2],
        )
        with self.assertRaises(ValueError):
            a.stats("independent", trial, rows[:2], ref)

    def test_graph(self):
        import campaign

        plan = list(campaign.plan())
        pos = {p.marker: i for i, p in enumerate(plan)}
        self.assertEqual(len(pos), len(plan))
        for role in a.ROLES:
            task = a.job(role)
            self.assertEqual(plan[pos[task.marker]], task)
            # Both teacher jobs write direct results before their final deliberating receipt.
            for target, source in zip(task.requires, (a.f.task, a.g), strict=True):
                self.assertEqual(target, source.marker("teacher", "direct"))
                self.assertIn(source.marker("teacher", "deliberating"), pos)
