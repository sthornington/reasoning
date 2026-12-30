import unittest
from unittest.mock import patch

import dense_alias_report as report
import dense_narrow_trial as trial

fit = trial.fit
n = trial.n


class CompactReplication(unittest.TestCase):
    def test_frozen_shapes(self):
        header, body, cpp = n.sources()
        self.assertIn("llama_model_n_params(model)==2324855808ULL", body)
        self.assertIn("FF=3072;", cpp)
        self.assertIn("Invalid id", cpp)
        self.assertIn("Hidden=3072", header)

    def test_midpoint(self):
        rows = [
            [
                20,
                1,
                [0.0, 0.0, 0.0, 2.0, 1.0 if i in fit.count.TWOS else -1.0, 0.0, 0.0],
            ]
            for i in range(16)
        ]
        self.assertEqual(fit.midpoint(rows), {"bias": 2.0, "interval": 2.0})
        rows[0][-1][4] = 5
        self.assertLess(fit.midpoint(rows)["interval"], 0)
        with self.assertRaises(ValueError):
            fit.midpoint(rows[:-1])

    def test_arms(self):
        self.assertIsNone(trial.adapter(trial.BASE))
        self.assertIsNone(trial.adapter(trial.BIASES))
        self.assertIsNone(trial.adapter(trial.COUNT))
        self.assertIsNone(trial.adapter(trial.RESET))
        self.assertNotEqual(trial.adapter(trial.SHUFFLE), trial.adapter(trial.OUTCOME))
        self.assertEqual(trial.adapter(trial.BONUS), trial.adapter(trial.OUTCOME))
        jobs = list(trial.jobs())
        self.assertEqual(len({j.key for j in jobs}), 10)
        self.assertEqual(len({j.marker for j in jobs}), 10)
        self.assertIn(trial.paired.marker(trial.paired.RESET), jobs[3].requires)
        for j, k in zip(jobs[3:], trial.ORDER, strict=True):
            self.assertEqual(j.marker, trial.marker(k))
            self.assertIn(fit.BIAS, j.requires)

    def test_tables(self):
        def scores(k, runner=report.trial):
            direct = k in (report.d.TEACHER, report.d.STUDENT)
            cells = {
                "choices": [0] * 68,
                "right": 68,
                "groups": set(range(17)),
                "completed": set(range(17)),
            }
            if not direct:
                cells.update(truth=1088, count=272, verified=set(range(17)))
            return [cells] * (2 if direct else 3), report.row(
                k, 136, 136, 136, "—", 290, 1.5
            )

        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("pathlib.Path.is_file", return_value=True),
            patch.object(report, "measure", scores),
            patch.object(
                n, "config", return_value={"bytes": 1381653536, "parameters": n.SIZE}
            ),
            patch.object(
                report.trial.a.d, "packed", return_value={"bytes": 1521970080}
            ),
            patch.object(
                fit,
                "records",
                return_value={
                    "files": {trial.OUTCOME: {"bytes": 12608}},
                    "offset": 1.0,
                },
            ),
            patch.object(fit, "checked", return_value={"bias": 1.0, "interval": -0.5}),
            patch.object(
                report, "read", return_value={"data": {"test": {"seconds": 2}}}
            ),
        ):
            tables = [*report.report(), *report.narrow()]
        blocks = [s for s in "\n".join(tables).split("\n\n") if s.startswith("|")]
        self.assertEqual(len(blocks), 4)
        for block in blocks:
            self.assertEqual(len({line.count("|") for line in block.splitlines()}), 1)
