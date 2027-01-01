"""The union replay never supplies a verdict or measurement."""

from unittest import TestCase

import dense_three_terminal_report as r

z = r.study


class Terminal(TestCase):
    def setUp(self):
        self.prompt = (17, 1049, 1050, 1051, 1052, 1053, 1054, 2)
        self.answer = (
            (57445, 1032, 1049, 1050, 1051, 1032, 1054, 1046, 1053, 2),
            " YES 123 6.5",
        )
        self.other = (
            (57445, 1032, 1052, 1053, 1054, 1032, 1054, 1046, 1053, 2),
            " YES 456 6.5",
        )
        self.case = z.Case(
            self.prompt, 1, 4, "YES", "123", 6.5, self.answer, self.answer
        )
        self.replies = [self.other if a == z.WRONG else self.answer for a in z.ORDER]

    def test_new_evidence(self):
        new = self.case._replace(original=None)
        replies = list(self.replies)
        replies[0] = replies[-1] = self.other
        old = z.validate(replies, [new], z.fit.BASE)
        edited = z.validate(self.replies, [new], z.fit.COMBINED)
        with self.assertRaises(ValueError):
            z.validate(replies, [new], z.fit.COMBINED)
        lines = r.assess([new], {z.fit.BASE: old, z.fit.COMBINED: edited})
        self.assertIn("| New | 1 | 1 | 0 | 1 | 1 | 0 |", lines)
        self.assertIn("| matched | both | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0 |", lines)
        self.assertIn("| combined | decoy | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 1 |", lines)

    def test_restore_and_interventions(self):
        for arm, bad in [
            (z.BOTH, self.other),
            (z.WRONG, self.answer),
            (z.RESET, self.other),
            (z.FORMAT, ((14089, *self.answer[0][1:]), "")),
        ]:
            replies = self.replies.copy()
            replies[z.ORDER.index(arm)] = bad
            with self.assertRaises(ValueError):
                z.validate(replies, [self.case], z.fit.BASE)
        with self.assertRaises(ValueError):
            r.sections([self.case._replace(edited=None, original=None)])

    def test_input_contents(self):
        from unittest.mock import patch

        with patch.object(z, "cases", return_value=[self.case]):
            rows = z.inputs()
        for index, (a, seq) in enumerate(zip(z.ORDER, rows, strict=True)):
            self.assertEqual(seq, [index, 0, 4 if a == z.WRONG else 1, 3, *self.prompt])
        self.assertIn("roles[]={2,6,15,16,17,6,19,20,21}", z.program())
        self.assertNotIn("bridge.chosen=4", z.program())
        build, original, edited = z.jobs()
        self.assertIn(build.marker, original.requires)
        self.assertIn(original.marker, edited.requires)
        self.assertIn(z.trial.marker(z.trial.TOOLS, z.fit.RESET), original.requires)
