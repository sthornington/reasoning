"""Tests for teacher-only changes, paired losses, rollback and scheduling."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import compact_mentor as cm
from compact_report import paired_controls, transfer_delta
from compact_transfer import DISTILL, jobs, model
from condition_study import MODES, file
from inquiry import write
from skills_probe import digest
from width_study import SEEDS


class MentorTests(unittest.TestCase):
    def test_measurement_pairs_require_two_complete_commands(self):
        from compact_report import measurement_overlap
        from condition_study import panel

        a = [{"uid": q.uid, "done": True, "text": q.gold} for q in panel("test")]
        b = [r.copy() for r in a]
        a[0]["text"] = "A wrong citation"
        b[7]["done"] = False
        b[9]["text"] = "F wrong project"
        a[5]["text"] = "unrecognized"
        result = measurement_overlap(a, b)
        self.assertEqual(result["Reverse"], [95, 95, 95, 94, 95, 0, 1])
        self.assertEqual(result["Lookup"], [48, 47, 48, 48, 47, 1, 0])
        self.assertEqual(result["Abstain"], [47, 48, 47, 47, 47, 0, 0])
        with self.assertRaises(ValueError):
            measurement_overlap(a, b[:-1])
        with self.assertRaises(ValueError):
            measurement_overlap(a[::-1], b)

    def test_action_overlap_keeps_all_failures(self):
        from compact_report import action_overlap
        from condition_study import panel

        a = [{"uid": q.uid, "done": True, "text": q.gold} for q in panel("test")]
        b = [r.copy() for r in a]
        a[0]["text"] = "none"
        b[1]["done"] = False
        a[2]["done"] = False
        b[2]["text"] = "bad"
        a[3]["text"] = "A wrong argument"
        b[4]["text"] = "U"
        self.assertEqual(action_overlap(a, b), (381, 380, 380, 1, 1, 1, 1, 1, 1, 1))
        with self.assertRaises(ValueError):
            action_overlap(a, b[::-1])

    def test_full_vocabulary_action_penalty(self):
        import torch
        import torch.nn.functional as F

        from condition_edit import loss, vocabulary_loss

        ids = torch.tensor([1, 3, 5, 0])
        labels = torch.tensor([0, 1, 2, 3, -1])
        z = torch.zeros(5, 7)
        z[:, 4] = 8
        z.requires_grad_()
        ref = torch.zeros(5, 4)
        restricted = loss(z[:, ids], labels, ref)
        full = vocabulary_loss(z, ids, labels, ref)
        self.assertGreater(full.item(), restricted.item() + 5)
        torch.testing.assert_close(full, F.cross_entropy(z[:4], ids))
        (old,) = torch.autograd.grad(restricted, z)
        self.assertTrue((old[:, 4] == 0).all())
        full.backward()
        self.assertTrue((z.grad[:4, 4] > 0).all())
        self.assertTrue((z.grad[-1] == 0).all())
        self.assertTrue((z.grad[torch.arange(4), ids] < 0).all())
        with self.assertRaises(ValueError):
            vocabulary_loss(z, torch.tensor([0, 1, 1, 3]), labels, ref)

    def test_invalid_command_counts(self):
        from compact_report import invalid_actions
        from condition_study import panel

        records = [{"uid": q.uid, "text": q.gold, "done": True} for q in panel("test")]
        self.assertEqual(invalid_actions(records), (0, 0))
        records[1]["text"] = "none"
        records[0]["text"] = "A? 4"
        records[2]["done"] = False
        self.assertEqual(invalid_actions(records), (2, 1))

    def test_competing_modes_use_the_same_projects(self):
        from condition_study import panel

        a, b, c, d = (panel("test")[j].uid for j in (0, 1, 16, 32))
        actual = paired_controls({a, b}, {c, d}, {a, d})
        self.assertEqual(actual[:7], (2, 2, 1, 1, 1, 2, "+0.00"))
        self.assertEqual(paired_controls({a}, {a}, set())[-1], "+0.00 to +0.00")
        with self.assertRaises(ValueError):
            paired_controls({"fit"}, set(), {a})

    def test_controls_can_run_before_long_student_panel(self):
        from campaign import plan

        jobs = list(plan())
        keys = [j.key for j in jobs]
        self.assertEqual(len(keys), len(set(keys)))
        for seed in SEEDS:
            baseline = keys.index("reasoning-guard-" + model(seed, "joint"))
            for arm in ("direct", "oracle", "randomheads"):
                name = model(seed, arm)
                self.assertLess(
                    keys.index("assemble-" + name), keys.index("reload-" + name)
                )
                self.assertLess(keys.index("reload-" + name), baseline)
                self.assertGreater(keys.index("mcp-" + name), baseline)

    def test_deliberation_gains_and_losses_are_paired(self):
        self.assertEqual(
            transfer_delta(set("abcde"), set("abf"), set("bcf"), set("bdeg")),
            (3, 2, 2, 2, 2, 1),
        )
        self.assertEqual(
            transfer_delta(set("ab"), set("ab"), set("ab"), set("ab")),
            (0, 0, 0, 0, 0, 0),
        )

    def test_teacher_source_identity(self):
        data = {
            "mentor": [1, 2, -1],
            "random": [1, 2, -1],
            "direct": [2, 3, -1],
            "oracle": [1, 3, -1],
        }

        def recipe(seed, kind):
            return {
                "source": "wide",
                "arm": kind,
                "sites": "other" if kind == "random" else "mapped",
                "targets": digest(data[kind]),
            }

        with (
            patch.object(cm, "recipe", side_effect=recipe),
            patch.object(cm, "verify", side_effect=lambda x: x + "-id"),
            patch.object(cm, "path_for", return_value=Path("/local/teacher")),
            patch.object(cm, "supervision", return_value=data),
        ):
            for arm, (base, mode) in DISTILL.items():
                info = cm.training_spec(SEEDS[0], arm)
                if arm in cm.VOCABULARY:
                    self.assertEqual(info["normalization"], "vocabulary")
                    self.assertEqual(
                        info,
                        {
                            **cm.training_spec(SEEDS[0], cm.VOCABULARY[arm]),
                            "normalization": "vocabulary",
                        },
                    )
                self.assertEqual(info["used"], 2)
                self.assertEqual(info["student"], model(SEEDS[0], base))
                self.assertEqual(info["source"], info["student"] + "-id")
                self.assertEqual(info["mapped_on"], "wide")
                self.assertEqual(info["sites"] == "other", mode == "randomheads")
                if mode == "randomheads":
                    self.assertEqual(info["targets"], digest(data["mentor"]))

    def test_checkpoints_reject_wrong_size_or_identity(self):
        with TemporaryDirectory() as tmp, patch.object(cm, "LAB", Path(tmp)):
            meta = {"digest": "new", "parameters": 2, "bytes": 4}
            training = {"source": "old", "student": "small"}
            write(cm.LAB / "small" / "export.json", {**meta, "digest": "old"})
            for name in ("small", "edit"):
                write(cm.LAB / name / "width.json", {"width": 5120})
            write(cm.LAB / "edit" / "validation.json", {"model": "new", "trainable": 1})
            cm.check_export("edit", training, meta)
            for key, bad in (("parameters", 3), ("bytes", 5), ("digest", "old")):
                with self.assertRaises(ValueError):
                    cm.check_export("edit", training, {**meta, key: bad})

    def test_exception_restores_projection(self):
        original = object()
        module = SimpleNamespace(weight=original)
        engine = SimpleNamespace(model=SimpleNamespace(requires_grad_=lambda _: None))
        layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=module))
        info = {"training": {"student": "small", "source": "before", "sites": []}}

        def broken_fit(engine, spec, mods, handles):
            mods[0].weight = object()
            raise RuntimeError("injected")

        with (
            TemporaryDirectory() as tmp,
            patch.object(cm, "LAB", Path(tmp)),
            patch.object(cm, "load_checked", return_value=(engine, "before")),
            patch.object(cm, "by_layer", return_value={0: []}),
            patch.object(cm, "layers_of", return_value=[layer]),
            patch.object(cm, "fit", side_effect=broken_fit),
            patch.object(cm, "replicated", return_value=[1.0]),
            patch.object(cm, "fingerprint", return_value="before"),
            self.assertRaisesRegex(RuntimeError, "injected"),
        ):
            cm.train(SEEDS[0], "mentor", info)
        self.assertIs(module.weight, original)

    def test_jobs_and_dependencies(self):
        from campaign import plan
        from dispatch_study import ROOT as LOOKUP
        from policy_cross import job as cross
        from policy_cross import transfer_models
        from reasoning_guard import job as guard
        from thinking_tools import job as tools

        runs = list(plan())
        self.assertEqual(len({j.key for j in runs}), len(runs))
        for seed in SEEDS:
            for arm, (base, _) in DISTILL.items():
                first = next(jobs(seed, [arm]))
                self.assertEqual(first.command[0], "./torch-run")
                self.assertIn(
                    LOOKUP / model(seed, base) / "complete.json", first.requires
                )
                for mode in MODES:
                    self.assertIn(file("teacher", "fit", mode), first.requires)
                for follow in (guard, tools, cross):
                    self.assertIn(follow(model(seed, arm)), runs)
            for entry in cm.long_jobs(seed):
                self.assertIn(entry, runs)
            for name in transfer_models(seed):
                self.assertIn(cross(name), runs)
