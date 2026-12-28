"""Replay every deadline path and verify independent teacher measurements."""

import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import writer_reference as w


class Reference(unittest.TestCase):
    def test_controller(self):
        tok = SimpleNamespace(decode=lambda tokens, **kw: "".join(map(str, tokens)))
        engine = SimpleNamespace(tok=tok)
        regular = w.Native(engine, "deliberating")
        direct = w.Native(engine, "direct")
        cap = w.live.reserve.CAP
        seen = []

        def sample(inputs, budget):
            seen.append((inputs, budget))
            if budget == cap:
                rows = [
                    [5, 35, 7, 2, 11],
                    [8] * cap,
                    [8, 2, 11],
                    [8] * (cap - 1) + [35],
                ]
            elif budget == 24:
                rows = [[4, 2], [6, 2]]
            else:
                rows = [[9, 2]]
            return [w.truncate(v, budget) for v in rows]

        regular.complete = direct.complete = sample
        results = w.live.reserve.generate(regular, direct, [[1, 34]] * 4)
        self.assertEqual([v.text for v in results], ["7", "4", "6", "9"])
        self.assertEqual(
            [v.state for v in results], ["closed", "limit", "early", "closed"]
        )
        self.assertEqual([v.tokens for v in results], [4, cap + 5, 7, cap + 2])
        self.assertEqual(seen[-1][0][1], [1, 34, 8, 35, 6566, 1058])
        self.assertRaises(ValueError, w.truncate, [3, 2, 7], 24)
        self.assertRaises(ValueError, w.truncate, [3, 6], 24)

    def test_actual_panel_protocol(self):
        def batch(requests):
            return [w.live.reserve.Reply("", 768, False, "limit") for _ in requests]

        plan = w.config("dense", "repeat")
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(w, "marker", return_value=Path(d) / "teacher.json"),
            patch.object(w, "runner", return_value=nullcontext(batch)),
            patch("torch.cuda.max_memory_allocated", return_value=1024**3),
        ):
            w.run("dense", "repeat")
            data = w.checked("dense", "repeat")
            self.assertEqual(data["peak"], 1024)
            self.assertEqual(data["answers"], 0)
            self.assertFalse(data["wins"])
            self.assertRaises(ValueError, w.checked, "student", "repeat")
        self.assertNotEqual(plan, w.config("student", "repeat"))

    def test_schedule(self):
        import campaign

        jobs = {j.key: j for j in campaign.plan()}
        for role in w.ROLES:
            for name in w.PANELS:
                job = w.job(role, name)
                self.assertEqual(job, jobs[job.key])
                self.assertIn(
                    w.config(role, name)["inputs"], [w.r.PINNED, w.live.PINNED]
                )
