import tempfile
import unittest
from pathlib import Path

import torch

import command_row as c


class CommandRow(unittest.TestCase):
    def test_mean_matches_gain_and_contrast_spares_protected_state(self):
        x = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
        pos = torch.tensor([True, True, False, False])
        gains = torch.tensor([4.0, 4.0])
        fit, mean = c.directions(x, pos, gains)
        self.assertAlmostEqual(float(x[pos].mean(0) @ (fit - mean)), 0, places=5)
        self.assertGreater(float(x[0] @ fit), 3.9)
        self.assertLess(abs(float(x[-1] @ fit)), 0.1)
        self.assertGreater(abs(float(x[-1] @ mean)), 1.9)
        with self.assertRaises(ValueError):
            c.directions(x, ~torch.zeros_like(pos), gains)

    def test_rollback(self):
        w = torch.zeros(4, 3)
        with self.assertRaises(RuntimeError), c.tied_change(w, 2, torch.ones(3)):
            self.assertEqual(float(w.sum()), 3.0)
            raise RuntimeError("test")
        self.assertEqual(float(w.sum()), 0.0)

    def test_one_range_only(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "source"
            new = Path(folder) / "new"
            src.write_bytes(b"abcdef")
            new.write_bytes(b"abXYef")
            c.verify_change(src, new, 2, b"XY")
            for bad in (
                b"abcdef",
                b"AbXYef",
                b"abXYef1",
                b"abXYe",
                b"abXYex",
                b"abZYef",
            ):
                new.write_bytes(bad)
                self.assertRaises(ValueError, c.verify_change, src, new, 2, b"XY")

    def test_command_segments(self):
        # Correct first piece with wrong name, then a correct completion after a forced first piece.
        labels = torch.tensor([c.TOKEN, 4061, 3, 2, c.TOKEN, 4061, 14, 32, 2, -1, -1])
        guesses = [c.TOKEN, 4061, 4, 2, 8, 4061, 14, 32, 2, c.TOKEN, 62]
        y = torch.zeros(len(guesses), c.TOKEN + 1)
        y[range(len(y)), guesses] = 1
        groups = [("ask", 4), ("ask", 5), ("given", 1), ("after", 1)]
        self.assertEqual(
            c.score(y, labels, groups),
            {
                "start": 1,
                "ct": 2,
                "name": 1,
                "stop": 2,
                "suffix": 1,
                "whole": 0,
                "given": 1,
                "after": 0,
            },
        )

    def test_queue(self):
        jobs = list(c.jobs())
        self.assertEqual(len(jobs), 10)
        self.assertEqual(len({j.key for j in jobs}), 10)
        self.assertRaises(ValueError, c.path, "cut-joint")

    def test_multiple_encodings(self):
        versions = [j for token in c.STUDIES for j in c.jobs(token)]
        self.assertEqual(len(versions), 25)
        self.assertEqual(len({j.key for j in versions}), 25)
        self.assertRaises(ValueError, c.spec, c.LEAD, c.EOS)
        inputs = torch.tensor([[0.0, 4.0, 1.0, 0.0], [3.0, 2.0, 5.0, -1.0]])
        self.assertEqual(c.margins(inputs, 2).tolist(), [-3.0, 2.0])
        self.assertEqual(c.margins(inputs, 1).tolist(), [3.0, -3.0])
