import unittest
from unittest.mock import patch

import dense_three_exchange_scores as r

m, t = r.ref, r.t


class SourceTests(unittest.TestCase):
    def test_identical_source_runtime(self):
        for p in m.PANELS:

            def config(size, p=p):
                physical = {
                    "model": str(size),
                    "adapter": "side" + str(size),
                    "bytes": size,
                    "parameters": size,
                }
                return {
                    "benchmark": "h",
                    "session": "s",
                    "audit": "a",
                    "exe": "e",
                    "panel": p,
                    "inputs": "i",
                    "source": "s",
                    "head": "same",
                    "native": "reader",
                    "alphabet": "ab",
                    "arm": "labels",
                    "model": physical,
                    "original": {"model": physical},
                }

            big, small = config(2), config(1)
            self.assertEqual(
                m.check_configs(p, big, small), (big["model"], small["model"])
            )
            for field in (
                "head",
                "native",
                "arm",
                "benchmark" if p == t.TOOL else "inputs",
            ):
                with self.assertRaises(ValueError):
                    m.check_configs(p, big, {**small, field: "changed"})
            with self.assertRaises(ValueError):
                m.check_configs(p, small, big)
            with self.assertRaises(ValueError):
                m.check_configs(p, big, big)

    def test_jobs(self):
        self.assertEqual(len(set(m.PANELS)), 4)
        for p in m.PANELS:
            job = m.job(p)
            self.assertEqual(job.command[-2:], (m.SCRIPT.name, p))
            self.assertIn(t.marker(t.BASE, p), job.requires)
            self.assertIn(job.marker, set(r.milestones()))
            self.assertNotEqual(job.marker, t.marker(t.BASE, p))
            self.assertIsNot(t.stage(t.BASE, p), m.stage(p))
            self.assertIs(m.reference.physical(t.BASE), t.m.old.trial.trial.physical)
            self.assertIsNot(m.reference.physical(t.BASE), t.physical(t.BASE))
        self.assertRaises(ValueError, m.job, t.TASK)

    def test_exact_retention(self):
        self.assertEqual(
            r.retention({1, 2, 3}, {2, 4, 6}, {1, 2, 4, 5}), (3, 4, 2, 2, 1, 1, 2, 2)
        )

    def test_malformed_openings(self):
        for raw, expected in (
            ("FACT", "missing"),
            ("FACT AB", "prefix"),
            ("FACT ABCD", "extra"),
            ("FACT ABC extra", "extra"),
            ("FACT A BC", "other"),
            ("FACT ABD", "other"),
        ):
            self.assertEqual(r.argument_error(raw, "ABC"), expected)
        needs = {1: "both", 2: "catalog", 3: "web"}
        bad = {1: "extra", 2: "prefix", 3: "prefix"}
        self.assertEqual(
            list(r.arguments("base", needs, {1, 3}, bad)),
            [
                "| base | All | 2 | 1 | 1 | 0 | 0 |",
                "| base | Source correct | 1 | 0 | 1 | 0 | 0 |",
            ],
        )

    def test_classification(self):
        req = ("facts", "A")
        cases = [
            (req, "FACT A", "exact"),
            (("facts", "B"), "FACT B", "key"),
            (("invalid", ""), "FACT bad", "format"),
            (("web", "X"), "WEB X", "tool"),
            (("answer", "A"), "YES 123 1.0", "early"),
            (("invalid", ""), "", "invalid"),
            (("cutoff", ""), "FACT A", "cutoff"),
            (("invalid", ""), "WEB bad", "tool"),
        ]
        for parsed, raw, bucket in cases:
            self.assertEqual(r.action_error(req, parsed, raw), bucket)
        with self.assertRaises(ValueError):
            r.action_error(req, ("mystery", "A"), "unknown")

    def test_conditional_coverage(self):
        needs = {1: "both", 2: "catalog", 3: "web"}
        source = {(0, 1): "exact", (1, 1): "early", (0, 2): "exact", (0, 3): "format"}
        small = {(0, 1): "tool", (0, 2): "exact", (0, 3): "exact"}
        rows = list(r.failures("small", needs, source, small))
        self.assertIn("| Web after catalog | 0 |", rows[2])
        self.assertIn("| Source first successes | 2 | 1 | 0 | 0 | 1 |", rows[3])
        self.assertIn(
            "| Web after catalog | 1 |",
            list(r.failures("source", needs, source, source))[2],
        )

    def test_missing_earlier_control(self):
        files = {m.marker(t.TOOL), t.marker(t.BEST, t.TOOL)}
        with patch("pathlib.Path.exists", lambda p: p in files):
            self.assertRaises(ValueError, r.available, t.TOOL)
            files.add(t.marker(t.BASE, t.TOOL))
            self.assertEqual(r.available(t.TOOL), [m.SOURCE, t.BASE, t.BEST])
