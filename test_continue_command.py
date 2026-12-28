"""Probe continuation where the incomplete command ended and guard its real stop."""

import unittest

import torch

import continue_command as c
import continue_report as cr
import exchange_answers as e


class ContinueWeb(unittest.TestCase):
    def test_stop_and_separator_must_be_on_the_same_case(self):
        record = {
            "start": [True, False, True, True, True, False],
            "space": [True, False, True, False, False, False],
        }
        self.assertEqual(cr.counts(record), [3, 2, 2, 1])

    def test_same_prompt_partial_and_complete(self):
        command = [*c.VERB, c.SPACE, 10, 11, 12, 13, 14, 15, 16]
        self.assertEqual(
            c.prefixes([[5, 6]], [command]), [[5, 6, *c.VERB], [5, 6, *command]]
        )
        self.assertRaises(ValueError, c.prefixes, [[5]], [[*command[:-1], c.EOS]])
        self.assertRaises(ValueError, c.prefixes, [[5]], [command[1:]])

    def test_only_spaces_are_valid_immediate_continuations(self):
        x = torch.tensor([[1.0, 2.0, 0.0], [0.0, 0.0, 3.0], [4.0, 1.0, 1.0]])
        record = c.measure(x, end=2, space=1)
        self.assertEqual(
            record,
            {
                "margin": [2.0, -3.0, 3.0],
                "start": [True, False, True],
                "space": [True, False, False],
            },
        )
        data = {k: v * 16 for k, v in record.items()}
        c.check_readout(data)
        data["space"][1] = True
        self.assertRaises(ValueError, c.check_readout, data)

    def test_strongest_layer_and_controls(self):
        base = {"margin": [1.0, -1.0] * 24}
        layers = {str(i): {"all": {"margin": [1.0 + i, -1.0] * 24}} for i in range(26)}
        layers["25"]["all"]["margin"] = [100.0, 100.0] * 24
        edits = c.plan({"base": base, "layers": layers})
        self.assertEqual(edits[c.FILES[-1]], (c.w.FIT, c.w.RAW, [24]))
        self.assertEqual(edits[c.FILES[0]][-1], [5, 12, 18, 24])
        self.assertEqual(edits[c.FILES[2]][-1], [5, 12, 18, 24])
        self.assertEqual(edits[c.FILES[2]][0], c.w.RAW)
        jobs = {j.command[-1]: j for j in e.jobs()}
        for k in c.FILES:
            self.assertEqual(c.t.receipt(k), c.DONE)
            self.assertIn(c.DONE, jobs[k].requires)
