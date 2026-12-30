"""The registration, denominator and rollback of the independent reasoning draws."""

import unittest
from itertools import pairwise
from unittest.mock import patch

import dense_holdout as h


class Holdout(unittest.TestCase):
    def setUp(self):
        h.panel.cache_clear()
        self.addCleanup(h.panel.cache_clear)

    def test_disjoint_balanced_pairs_and_no_reused_games(self):
        with patch.object(h, "excluded", return_value=frozenset()):
            qs, games = h.panel((812635102, 72173121))
        self.assertEqual(len(qs), 224)
        self.assertEqual(len(games), 24)
        _, families = h.live.paired_questions(
            qs, dict.fromkeys([q.uid for q in qs], True)
        )
        self.assertEqual(
            {k: len(v) for k, v in families.items()},
            dict.fromkeys(h.repeat.DOMAINS, 16),
        )
        for domain, items in families.items():
            self.assertEqual(sum(k.startswith("draw0-") for k in items), 8, domain)
        self.assertRaises(ValueError, h.panel, (78, 79))
        with patch.object(h, "excluded", return_value={qs[0].prompt}):
            h.panel.cache_clear()
            self.assertRaises(ValueError, h.panel, (812635102, 72173121))

    def test_authoritative_inputs_and_checkpoints(self):
        registration = {"seeds": [41, 114]}
        record = {"registration": registration, "digest": h.digest(registration)}
        with (
            patch.object(h, "registration", return_value=registration),
            patch.object(h, "read", return_value=record),
        ):
            self.assertEqual(h.seal(), record)
            record["digest"] = "not the same"
            self.assertRaises(ValueError, h.seal)
        self.assertEqual(h.model(h.RESET), h.d.PACKED)
        self.assertRaises(ValueError, h.marker, "arbitrary")
        commands = list(h.jobs())
        self.assertEqual(commands[0].marker, h.INPUTS)
        self.assertEqual(commands[1].command[0], "./vllm-run")
        for previous, job in pairwise(commands[1:]):
            self.assertIn(previous.marker, job.requires)
            self.assertIn(h.SEAL, job.requires)
            self.assertEqual(job.command[0], "flock")

    def test_reporting_counts_each_draw(self):
        first = {"draw0-x", "draw0-y", "draw1-z"}
        scores = {k: set() for k in h.repeat.DOMAINS}
        scores["order"] = scores["unaided"] = first
        scores["games"] = {"1", "4", "17"}
        record = {"calls": [[1, []]], "buffers": {"model": 2.0}}
        with (
            patch.object(h, "dataset", return_value=None),
            patch.object(h, "checked", return_value=scores),
            patch.object(h, "read", return_value=record),
            patch("pathlib.Path.is_file", return_value=True),
        ):
            lines = h.report()
        self.assertIn("| teacher | unaided | 2 | 1 | — | — | — | — | — |", lines)
        self.assertIn("| uniform | games | 2 | 1 | 0 | 0 | 0 | 0 | 0 |", lines)
        self.assertIn("| uniform | unaided | 2 | 1 | 0 | 0 | 0 | 0 | 0 |", lines)
        self.assertTrue(any("did not pass" in l for l in lines))
        for table in "\n".join(lines).split("\n\n"):
            if table.startswith("|"):
                self.assertEqual(
                    len({line.count("|") for line in table.splitlines()}), 1
                )

    def test_paired_distribution_and_registered_direction(self):
        r = h.retention
        self.assertEqual(r.interval([(2, 1, 1)]), (-2, 2))
        self.assertEqual(r.interval([(16, 16, 0), (8, 0, 8)]), (8, 8))
        self.assertEqual(r.interval([(16, 0, 0)] * 6), (0, 0))
        self.assertRaises(ValueError, r.interval, [(3, 2, 2)])

        def panel(values):
            scores = {k: set() for k in r.SKILLS}
            scores["unaided"] = scores["order"] = set(values)
            return scores

        a, b = "draw0-a", "draw1-b"
        base = panel([])
        winner = panel([a, b])
        inputs = {"uniform": base, "matched-ffn": base, "restored-ffn": winner}
        pairs = [("uniform", "restored-ffn"), ("matched-ffn", "restored-ffn")]
        lines = r.report(inputs, panel([a]), pairs, fresh=True)
        self.assertTrue(any("meets the registered" in line for line in lines))
        self.assertTrue(
            any(
                "| Both | uniform | restored-ffn | 2 | 0 | 1 | 0 | +2 |" in line
                for line in lines
            )
        )
        inputs["matched-ffn"] = panel([b])
        lines = r.report(inputs, panel([a]), pairs, fresh=True)
        self.assertTrue(any("did not pass" in line for line in lines))
