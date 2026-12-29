"""Scheduling, matched panels, answer checks and activation-score invariants."""

import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import campaign
import rolling_study
from extended_study import gated
from rolling_study import ROLES, adjust, pick, training_rows
from rolling_tasks import KINDS, panel
from skills_probe import digest
from transfer import soft_loss
from width_study import contrast_energy, select


class QueueTests(unittest.TestCase):
    def test_dependencies_retry_and_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = campaign.Work("first", root / "a", ())
            two = campaign.Work("second", root / "b", (), (one.marker,))
            three = campaign.Work("third", root / "c", ())
            tasks = [one, two, three]
            self.assertEqual(campaign.choose(tasks, {}, 1)[0], one)
            retry = {"first": {"tries": 1, "retry_at": 5}}
            self.assertEqual(campaign.choose(tasks, retry, 1)[0], three)
            self.assertEqual(campaign.choose(tasks, retry, 6)[0], one)
            retry["first"]["tries"] = 2
            self.assertEqual(campaign.choose(tasks, retry, 7)[0], three)
            one.marker.write_text("ok")
            self.assertEqual(campaign.choose(tasks, retry, 7)[0], two)
            two.marker.write_text("ok")
            three.marker.write_text("ok")
            self.assertIsNone(campaign.choose(tasks, {}, 9)[0])

    def test_replenishment(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rolling_study, "WAVES", Path(tmp)),
        ):
            keys = {j.key for j in campaign.plan()}
            self.assertEqual(len(keys), len(list(campaign.plan())))
            for index in range(11):
                jobs = list(rolling_study.next_panel())
                self.assertEqual(len(jobs), len(ROLES))
                self.assertEqual(jobs[0].key, f"wave-{index}-teacher")
                self.assertTrue(all(jobs[0].marker in job.requires for job in jobs[1:]))
                for job in jobs:
                    job.marker.parent.mkdir(parents=True, exist_ok=True)
                    job.marker.write_text("complete")
                self.assertTrue(
                    any(j.key == f"wave-{index + 1}-teacher" for j in campaign.plan())
                )

    def test_interrupted_panel_resumes_from_saved_batch(self):
        import json
        from unittest.mock import Mock

        questions = panel(0, "eval", dict.fromkeys(KINDS, 3))[:6]
        model = Mock()
        model.generate.side_effect = [
            [(r.answer, 1, True) for r in questions[:3]],
            RuntimeError("simulated stop"),
            [(r.answer, 1, True) for r in questions[3:]],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "eval.json"
            args = (model, questions, dest, "original", {"index": 0}, 3, "control", 0)
            with self.assertRaises(RuntimeError):
                rolling_study.evaluate(*args)
            self.assertFalse(dest.exists())
            self.assertTrue(dest.with_suffix(".partial").is_file())
            rolling_study.evaluate(*args)
            self.assertTrue(
                all(r["correct"] for r in json.loads(dest.read_text())["rows"])
            )
            self.assertEqual(model.generate.call_count, 3)

    def test_worker_moves_on_after_error_and_obeys_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            bad = campaign.Work("bad", folder / "bad", ("/usr/bin/false",))
            good = campaign.Work(
                "good", folder / "good", ("/usr/bin/tee", str(folder / "good"))
            )
            with (
                patch.multiple(
                    campaign,
                    ROOT=folder,
                    PAUSE=folder / "pause",
                    STATE=folder / "state.json",
                    FAILURES=folder / "failures.json",
                    MIN_FREE=0,
                ),
                patch.object(campaign, "plan", return_value=[bad, good]),
                # Synthetic jobs have no shared model files. Keep the queue
                # test independent of any real local deployment receipts.
                patch("identical_trials.distinct", side_effect=lambda jobs: jobs),
            ):
                self.assertEqual(campaign.step(), 0)
                with patch("campaign.subprocess.run") as launch:
                    campaign.PAUSE.touch()
                    self.assertEqual(campaign.step(), 60)
                    launch.assert_not_called()
                    campaign.PAUSE.unlink()
                    launch.return_value.returncode = 0
                    launch.side_effect = lambda *a, **kw: (
                        good.marker.write_text("ok"),
                        launch.return_value,
                    )[1]
                    self.assertEqual(campaign.step(), 0)
                    self.assertEqual(launch.call_args.args[0], good.command)

    def test_difficulty_and_selection(self):
        self.assertEqual(adjust(3, 15, 16), 4)
        self.assertEqual(adjust(8, 16, 16), 8)
        self.assertEqual(adjust(2, 0, 16), 2)
        self.assertEqual(adjust(5, 7, 16), 4)
        self.assertEqual(adjust(4, 12, 16), 4)
        base = {"pairs": 100, "archive": 100, "reason": 100}
        a = {"pairs": 120, "archive": 80, "reason": 130}
        b = {"pairs": 92, "archive": 91, "reason": 94}
        self.assertEqual(pick(base, {"a": a, "b": b}), "b")

    def test_fresh_pairs_and_calculations(self):
        for i in range(7):
            d = dict.fromkeys(KINDS, i + 2)
            fit = panel(i, "fit", d)
            test = panel(i, "eval", d)
            self.assertFalse({q.prompt for q in fit} & {q.prompt for q in test})
            for questions, n in ((fit, 256), (test, 128)):
                self.assertEqual(len(questions), n)
                for a, b in zip(questions[::2], questions[1::2], strict=True):
                    self.assertNotEqual(a.answer, b.answer)
                    self.assertNotEqual(a.prompt, b.prompt)
                    self.assertEqual(a.uid[:-1], b.uid[:-1])
                for q in questions:
                    if q.domain == "balance":
                        numbers = list(map(int, re.findall(r"\d+", q.prompt)))
                        self.assertEqual(
                            int(q.answer), numbers[0] * numbers[1] - sum(numbers[2:])
                        )
                    if q.domain == "grid":
                        nums = re.findall(r"\d+", q.prompt)
                        x, y = map(int, nums[:2])
                        for direction, n in re.findall(
                            r"(up|down|right|left) (\d+)", q.prompt
                        ):
                            if direction == "up":
                                y += int(n)
                            if direction == "down":
                                y -= int(n)
                            if direction == "right":
                                x += int(n)
                            if direction == "left":
                                x -= int(n)
                        self.assertEqual(
                            int(q.answer), x if "final x" in q.prompt else y
                        )

    def test_identical_teacher_control_prompts(self):
        questions = panel(2, "fit", dict.fromkeys(KINDS, 3))[:4]
        data = {
            "digest": digest(questions),
            "rows": [
                {
                    "uid": r.uid,
                    "domain": r.domain,
                    "pred": v,
                    "correct": False,
                    "done": bool(v),
                }
                for r, v in zip(questions, ["bad", "x" * 40, "", "no"], strict=True)
            ],
        }
        a, b = [training_rows(questions, data, flag) for flag in (True, False)]
        self.assertEqual(len(a), 2)
        self.assertEqual([r["user"] for r in a], [r["user"] for r in b])
        self.assertNotEqual(a[0]["gold"], b[0]["gold"])
        self.assertEqual(
            gated([{"uid": "a", "done": True, "length": 128, "correct": True}], 128),
            {"a": 0},
        )


class SurgeryTests(unittest.TestCase):
    def test_score_cancels_common_digit_shift(self):
        x = torch.tensor(
            [[1.0, 1.0], [3.0, 5.0], [2.0, 6.0], [4.0, 8.0], [3.0, 9.0], [5.0, 11.0]]
        )
        self.assertTrue(torch.equal(contrast_energy(x), torch.tensor([0.0, 4.0])))
        energy = torch.arange(8, dtype=torch.float32)
        context = energy.flip(0)
        self.assertEqual(
            select(energy, context, 4, "context", 7).tolist(), [0, 5, 6, 7]
        )
        self.assertEqual(select(energy, context, 4, "energy", 7).tolist(), [4, 5, 6, 7])
        for rule in ("energy", "context", "shuffled", "random"):
            a = select(energy, context, 4, rule, 1917)
            self.assertEqual(len(a.unique()), 4)
            self.assertTrue(torch.equal(a, select(energy, context, 4, rule, 1917)))

    def test_distillation_gradient(self):
        student = torch.randn(5, 16, requires_grad=True)
        teacher = torch.randn(5, 16, requires_grad=True)
        soft_loss(student, teacher).backward()
        self.assertGreater(student.grad.norm(), 0)
        self.assertIsNone(teacher.grad)
        self.assertLess(abs(soft_loss(student, student).item()), 1e-5)
