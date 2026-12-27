"""A deployment must have its own answers, matched evidence and precision reference."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dispatch_portable import MODES, NAMES, jobs, matched, relative
from dispatch_study import evaluate, examples, outcomes
from inquiry import write
from research_trial import action, malformed_reason
from width_study import read


class DeployTests(unittest.TestCase):
    def test_bad_arguments_are_not_calls(self):
        for text, reason in [
            ("fact Word", "case"),
            ("FACT Name Here", "arity"),
            ("FACT NoSuchEntry", "name"),
            ("WEB 1000-42", "month"),
            ("YES", "answer"),
        ]:
            self.assertEqual(action(text, True)[0], "invalid")
            self.assertEqual(malformed_reason(text), reason)

    def test_quantization_depends_on_same_bf16_model(self):
        planned = list(jobs())
        self.assertEqual(len(planned), 6)
        by_name = {job.key: job for job in planned}
        for name in NAMES:
            for fmt in ["Q4_K_M", "Q6_K"]:
                self.assertIn(
                    by_name[f"deploy-{name}-BF16"].marker,
                    by_name[f"deploy-{name}-{fmt}"].requires,
                )

    def test_identity_and_folder(self):
        answers = {(q.system, q.user): q.gold for q in examples("test")}

        class Engine:
            def generate(self, prompts, budget):
                return [(answers[p], 1, True) for p in prompts]

        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            base = Path(d)
            evaluate(Engine(), "BF16", "test", "weights-a", root=base)
            self.assertEqual(
                sum(outcomes(read(base / "BF16/test.json"), "test")[-1].values()), 48
            )
            with self.assertRaises(ValueError):
                evaluate(Engine(), "BF16", "test", "weights-b", root=base)

    def test_different_records_rejected(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch("dispatch_portable.OUT", Path(d)),
        ):
            base = Path(d)
            data = {"rows": [{"uid": "1"}], "digest": "snapshot"}
            for mode in MODES:
                for folder in (base / "teacher", base / relative("student", "BF16")):
                    write(folder / (mode + ".json"), data)
            meta = {"snapshots": dict.fromkeys(MODES, "snapshot")}
            self.assertEqual(len(matched("student", "BF16", meta)), 3)
            write(folder / "independent.json", {**data, "digest": "changed"})
            with self.assertRaises(ValueError):
                matched("student", "BF16", meta)
