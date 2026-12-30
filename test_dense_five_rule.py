import unittest
from unittest.mock import patch

import dense_five_rule as f
import dense_five_rule_report as r


class Five(unittest.TestCase):
    def test_design(self):
        self.assertEqual([len(x) for x in f.structures().values()], [110, 28])
        a, b = (f.generate(seed) for seed in (1128, 873))
        self.assertEqual(len({x.prompt for x in a + b}), 448)
        self.assertEqual(
            len(f.ref.orders((a, [[i, 34] for i in range(224)], None))[2]), 224
        )
        for q in a:
            with self.assertRaises(ValueError):
                f.check_text(q._replace(prompt=q.prompt.replace("five", "six")))
        with self.assertRaises(ValueError):
            f.validate(a[:220])

    def test_paired_accounting(self):
        qs = f.generate(873)
        hits = [q.answer.casefold() for q in qs]
        self.assertEqual(
            [len(r.measure(qs, hits)[k]) for k in r.KEYS], [112, 112, 56, 112, 112, 224]
        )
        hits[0] = hits[3] = ""
        scores = r.measure(qs, hits)
        self.assertEqual(
            [len(scores[k]) for k in r.KEYS], [110, 111, 55, 111, 111, 222]
        )
        with self.assertRaises(ValueError):
            r.measure(qs, hits[1:])

    def test_fixed_files(self):
        jobs = list(f.jobs())
        self.assertEqual(len({j.key for j in jobs}), 9)
        self.assertIn(f.INPUTS, jobs[1].requires)
        self.assertIn(f.clock.DONE, jobs[1].requires)
        for arm, job in zip(f.ARMS, jobs[2:], strict=True):
            self.assertIn(f.TEACHER, job.requires)
            self.assertEqual(job.marker, f.marker(arm))
        with self.assertRaises(ValueError):
            f.files("unknown")

    def test_unchanged_choice(self):
        qs = f.generate(873)
        vals = [[i, 34] for i in range(224)]
        spec = {
            "models": {key: {"model": "A", "adapter": "B"} for key in f.ARMS},
            "opening": 888,
        }
        panel = qs, vals, {"data": spec, "digest": "C"}
        from pathlib import Path

        fake = Path(f.__file__)
        with (
            patch.object(
                f, "files", return_value=((fake, fake), spec["models"][f.FORCED])
            ),
            patch.object(f.p, "built", return_value={}),
            patch.object(f.trial.n, "built", return_value={}),
            patch.object(f.live, "verify_panel_inputs"),
            patch.object(f, "read", return_value={"digest": "foo"}),
        ):
            for arm in f.ARMS:
                _, views, _, _, launch = f.layout(arm, panel)
                self.assertEqual(launch[-1] == "888", arm == f.FORCED)
                self.assertEqual(
                    views[f.ref.b.FIRST][0]["forced"], 888 if arm == f.FORCED else None
                )
