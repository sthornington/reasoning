import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import dense_three_action_prefix_report as report
import dense_three_operand_resume as resume

t = report.t
z = t.z


class PrefixTest(unittest.TestCase):
    def test_bound_tied(self):
        for labels in product([False, True], repeat=5):
            vals = [2, 1, 3, 2, 3]
            best = max(
                sum((x >= k) == y for x, y in zip(vals, labels, strict=True))
                for k in (1, 2, 3, 4)
            )
            self.assertEqual(report.bound(vals, labels), best)
            self.assertEqual(
                report.bound([0] * 5, labels), max(sum(labels), 5 - sum(labels))
            )
        with self.assertRaises(ValueError):
            report.bound([1, 2], [False])

    def test_matched_prompts(self):
        self.assertEqual(t.sample(), t.sample())
        self.assertEqual(len(set(t.inputs(t.CPU))), 48)
        self.assertEqual(len(set(t.inputs(t.GPU))), 768)
        self.assertEqual(sum(i >= 288 for i in t.sample()), 6)
        self.assertEqual([t.inputs(t.GPU)[i] for i in t.sample()], t.inputs(t.CPU))

    def test_build_and_replay(self):
        self.assertEqual(z.DEPTH[z.EDGE], 1 + z.SITE)
        self.assertEqual(z.DEPTH[z.BUFFER], 2 + z.SITE)
        self.assertEqual(z.DEPTH[z.FULL], z.DEPTH[z.RESTORE])
        self.assertIn("layer==10 && layer<depth", z.program(z.n.runner.TOOLS))
        self.assertIn("probe.count==depth", z.program(z.n.runner.TOOLS))
        with self.assertRaises(ValueError):
            z.layout(bytearray(64), [], False, 10)
        a, b, c = t.jobs()
        self.assertIn(a.marker, b.requires)
        self.assertIn(b.marker, c.requires)
        self.assertEqual(c.command[-1], "gpu")
        self.assertEqual(b.command[-1], "cpu")

    def test_recovery_requires_verified_pending(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "unit.json"
            pend = dest.with_suffix(".pending")
            pend.write_text("invalid")
            with (
                patch.object(resume.h, "marker", return_value=dest),
                patch.object(resume.h, "checked", side_effect=ValueError("stale")),
            ):
                with self.assertRaises(ValueError):
                    resume.recover("fresh")
                self.assertTrue(pend.exists())
                self.assertFalse(dest.exists())
            with (
                patch.object(resume.h, "marker", return_value=dest),
                patch.object(resume.h, "checked") as check,
            ):
                resume.recover("fresh")
                self.assertTrue(dest.exists())
                self.assertFalse(pend.exists())
                self.assertEqual(check.call_args_list[0].args, ("fresh", pend))
                self.assertEqual(check.call_args_list[1].args, ("fresh",))

    def test_precheck(self):
        order = []
        with (
            patch.object(resume.h.c, "study") as study,
            patch.object(resume, "recover"),
            patch.object(resume.h, "run", side_effect=lambda: order.append("run")),
        ):
            study.return_value.checked.side_effect = lambda *args: order.append(
                "reference"
            )
            resume.run()
        self.assertEqual(order, ["reference", "run"])
        self.assertEqual(list(resume.jobs())[-1].command[-1], resume.SCRIPT.name)
