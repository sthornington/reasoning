import unittest
from unittest.mock import patch

import dense_action_parent as parent
import dense_action_report as report


class WideControl(unittest.TestCase):
    def test_private_modules_share_code_without_leaking_configuration(self):
        source = parent.compact
        ac = source.f.ac
        cap, fit, trial, panel = parent.stages()
        self.assertIs(parent.stages(), parent.stages())
        self.assertIs(panel.action, trial)
        self.assertIs(panel.f, fit)
        self.assertIs(trial.f, fit)
        self.assertIs(fit.ac, cap)
        self.assertIsNot(ac, cap)
        self.assertIsNot(cap.config, ac.config)
        self.assertIs(source.action.f.ac, ac)
        self.assertEqual(cap.FILES, ("wide",))
        self.assertNotIn(parent.KEY, ac.FILES)
        for original, copy in zip(
            (ac, source.f, source.action, source), parent.stages(), strict=True
        ):
            self.assertEqual(original.__file__, copy.__file__)
            self.assertIsNot(original, copy)
        self.assertEqual(cap.sources(8448, 3244981248), ac.sources(8448, 3244981248))

    def test_verify_parent_and_leave_input_unchanged(self):
        info = {"parameters": 3245718528}
        with patch.object(parent.base.pack, "verify", return_value=(info, ())):
            cfg, files = parent.weights(parent.KEY)
            self.assertNotIn("widths", info)
            self.assertEqual(cfg["widths"], [8448] * 26)
            self.assertEqual(files, ())
            with self.assertRaises(ValueError):
                parent.weights("peak-23")
            info["parameters"] -= 1
            with self.assertRaises(ValueError):
                parent.weights(parent.KEY)

    def test_check_label_alignment_before_fitting(self):
        cap, fit, *_ = parent.stages()
        x = {"tokens": [1, 2], "records": [[0, 0, 3, 1, 8]]}
        y = {"tokens": [1, 2], "records": [[0, 0, 3, 1, 7]]}
        with (
            patch.object(cap, "checked", return_value=x),
            patch.object(parent.compact.f.ac, "checked", return_value=y),
            patch.object(fit, "run") as execute,
        ):
            parent.check_labels()
            y["records"][0][3] = 2
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                parent.run("fit")
            execute.assert_not_called()
            y["records"] = x["records"]
            y["tokens"] = [2, 1]
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                parent.check_labels()

    def test_order_controls_and_restore(self):
        runs = list(parent.jobs())
        self.assertEqual(len({s.marker for s in runs}), 18)
        self.assertEqual(runs[0].command[-2:], (parent.SCRIPT, "capture"))
        self.assertIn(parent.compact.f.ac.marker("peak-23"), runs[0].requires)
        self.assertEqual(runs[1].command[-1], "--action-parent")
        self.assertIn(runs[0].marker, runs[1].requires)
        for idx, family in ((2, "comparisons"), (8, "transfer")):
            self.assertEqual(
                runs[idx].command[-4:], (parent.SCRIPT, "test", "joint", family)
            )
            self.assertIn(runs[1].marker, runs[idx].requires)
            for s in runs[idx : idx + 5]:
                self.assertIn(s.marker, runs[idx + 5].requires)
        self.assertIn(runs[2].marker, runs[8].requires)
        self.assertEqual(runs[14].command[-3:], (parent.SCRIPT, "broad", "joint"))
        for idx, s in enumerate(runs):
            if idx != 1:
                self.assertEqual(s.command[:2], ("flock", ".local/gpu.lock"))

    def test_count_only_development_comparisons_but_all_transfer(self):
        tasks = {
            parent.KEY: {"pairs": ({(0,), (8,), (9,)}, {(0,), (8,)})},
            "small": {"pairs": ({(8,), (10,)}, {(8,)})},
        }
        first = report.control_table(tasks, report.t.BOUND)
        self.assertIn("| small | pairs | Items | 2 | 2 | 1 | 1 | 1 |", first)
        self.assertIn("| small | pairs | Groups | 1 | 1 | 1 | 0 | 0 |", first)
        second = report.control_table(tasks, report.t.TRANSFER)
        self.assertIn("| small | pairs | Items | 3 | 2 | 1 | 1 | 2 |", second)
        self.assertIn("| small | pairs | Groups | 2 | 1 | 1 | 0 | 1 |", second)
