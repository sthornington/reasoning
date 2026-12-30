from pathlib import Path
from unittest import TestCase

import dense_static_reason as s


class StandaloneDeployment(TestCase):
    def test_reason_engine_requires_adapter_key_absent(self):
        tools = {
            "model": "cut",
            "role": "run",
            "fit": "fit",
            "driver": "tool",
            "adapter": None,
        }
        parent = {"model": "base", "role": "parent", "mode": "reserve"}
        path = Path(__file__)
        plan = s.reason_plan(parent, tools, path)
        self.assertNotIn("adapter", plan)
        self.assertEqual(plan["model"], "cut")
        self.assertEqual(plan["driver"], "tool")
        self.assertEqual(plan["mode"], "reserve")
        self.assertEqual(plan["tool_run"], s.checksum(path))
        self.assertEqual(plan["reason_driver"], s.checksum(Path(s.__file__)))
        self.assertEqual(parent["model"], "base")
        for data in ({**tools, "adapter": "a"}, {}):
            with self.assertRaises(ValueError):
                s.reason_plan(parent, data, path)
        for adapter in ("a", None):
            with self.assertRaises(ValueError):
                s.reason_plan({**parent, "adapter": adapter}, tools, path)

    def test_drivers_and_prerequisites_preserved(self):
        for old, new in ((s.cue.study, s.sorts), (s.verdict.study, s.verdicts)):
            self.assertEqual(list(old.jobs(s.v.TOOLS)), list(new.jobs(s.v.TOOLS)))
            for a, b in zip(old.jobs(s.v.THINK), new.jobs(s.v.THINK), strict=True):
                self.assertEqual(
                    (a.key, a.marker, a.requires), (b.key, b.marker, b.requires)
                )
                i = a.command.index(new.script)
                self.assertEqual(b.command[:i], a.command[:i])
                self.assertEqual(
                    b.command[i : i + 2], ("dense_static_reason.py", new.name)
                )
                self.assertEqual(b.command[i + 2 :], a.command[i + 1 :])
                self.assertEqual(b.command[-1], s.v.THINK)
