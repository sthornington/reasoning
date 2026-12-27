"""Check the paired name intervention and separation of command from argument."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import argument_study as study
from width_study import read


class ArgumentTests(unittest.TestCase):
    def test_pairs(self):
        seen = set(study.TOPICS)
        months = set()
        for split, n in study.COUNTS.items():
            rows = study.panel(split)
            self.assertEqual(len(rows), 8 * n)
            for j in range(0, len(rows), 8):
                q = rows[j : j + 8]
                a, b = q[0].a, q[0].b
                self.assertFalse(seen & {a, b})
                seen.update((a, b))
                month = q[-1].gold.split()[1]
                self.assertNotIn(month, months)
                months.add(month)
                self.assertEqual(
                    [x.gold.split()[1] for x in q], [a, b, a, b, b, a, month, month]
                )
                for k in (2, 4):
                    self.assertEqual(
                        q[k].user.replace("first", "second"), q[k + 1].user
                    )
                    self.assertLess(
                        q[k].user.index(" " + q[k].gold.split()[1] + " "),
                        q[k].user.index(" " + q[k + 1].gold.split()[1] + "."),
                    )
                self.assertTrue(all(month not in r.user for r in q[:6]))

    def test_score_controls(self):
        qs = study.panel("test")
        gold = {q.user: q.gold for q in qs}

        class Echo:
            def generate(self, prompts, budget, continuation):
                self_limit = study.LIMIT
                if budget != self_limit:
                    raise ValueError
                return [
                    (gold[u] if not continuation else gold[u].split()[1], 3, True)
                    for s, u in prompts
                ]

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "ROOT", Path(d)),
            patch("builtins.print"),
        ):
            study.evaluate(Echo(), "stub", "id", "test")
            file = Path(d) / "stub/test.json"
            data = read(file)
            self.assertTrue(
                all(all(v.values()) for v in study.scores(data, "test").values())
            )
            data["free"][2]["text"] = data["free"][3]["text"]
            s = study.scores(data, "test")
            self.assertFalse(s["all"][0])
            self.assertFalse(s["free_choice"][0])
            self.assertTrue(s["prefix_choice"][0] and s["verb"][0])
            with self.assertRaises(ValueError):
                study.evaluate(Echo(), "stub", "changed", "test")
            data["prefix"].pop()
            with self.assertRaises(ValueError):
                study.scores(data, "test")


class ContrastTests(unittest.TestCase):
    def test_position_and_name_bias(self):
        import torch

        from argument_map import contrasts, target

        x = torch.tensor([6.0, 0.0, 12.0, 4.0, -6.0, 2.0], dtype=torch.float64)
        solo, choice = contrasts(x)
        self.assertEqual(solo.item(), 3)
        self.assertEqual(choice.item(), 4)
        offset = torch.tensor([5.0, 5.0, 8.0, 8.0, 3.0, 3.0])
        torch.testing.assert_close(contrasts(x + offset), contrasts(x))
        torch.testing.assert_close(
            target({"rows": [{"difference": v.item()} for v in x[2:]]}), choice
        )
        with self.assertRaises(ValueError):
            contrasts(x[1:])

    def test_equal_budget(self):
        import torch

        from argument_map import DEPTH, HEADS, RADIUS, fit, gains

        g = torch.Generator().manual_seed(261)
        z = torch.randn(192, generator=g, dtype=torch.float64)
        dz = torch.randn(192, DEPTH * HEADS, generator=g, dtype=torch.float64)
        y = torch.randn(32, generator=g, dtype=torch.float64)
        sites, edits = fit(z, dz, y)
        self.assertEqual(fit(z, dz, y, sites)[1], edits)
        values = {k: gains(v, "cpu") for k, v in edits.items()}
        for v in values.values():
            self.assertAlmostEqual((v - 1).norm().item(), RADIUS, 5)
            self.assertTrue((v > 0).all())
        torch.testing.assert_close(
            values["teacher"] + values["reverse"],
            torch.full_like(values["teacher"], 2.0),
        )
        self.assertFalse(torch.equal(values["teacher"], values["rotated"]))
        self.assertFalse(((values["teacher"] != 1) & (values["random"] != 1)).any())

    def test_bad_controls(self):
        import torch

        from argument_map import matched_solution

        x = torch.ones(4, 3)
        with self.assertRaises(ValueError):
            matched_solution(x, torch.ones(3), x)
        with self.assertRaises(ValueError):
            matched_solution(x, torch.ones(4), x * 0)

    def test_scale_matches_preprojection_intervention(self):
        import torch
        from torch.nn.functional import linear

        from argument_edit import scale_weight

        w = torch.randn(7, 20)
        s = torch.tensor([0.8, 1, 1.2, 1])
        x = torch.randn(8, 20)
        updated = scale_weight(w, s, 5)
        torch.testing.assert_close(
            linear(x, updated), linear(x * s.repeat_interleave(5), w)
        )
        self.assertTrue(torch.equal(w[:, 5:10], updated[:, 5:10]))
        with self.assertRaises(ValueError):
            scale_weight(w, s, 4)

    def test_extra_fields_are_distinct(self):
        from argument_report import parts

        qs = study.panel("test")
        rows = [{"uid": q.uid, "done": True, "text": q.gold} for q in qs]
        rows[0]["text"] += " 42"
        rows[1]["text"] = qs[0].gold
        self.assertEqual(
            parts({"free": rows}, "test", "solo", "free"), [78, 1, 1, 0, 0, 0]
        )

    def test_head_composition_source_and_dual_replay(self):
        import torch

        import argument_edit as edit
        from inquiry import write
        from width_study import SEEDS

        seed = SEEDS[0]
        common = {"source": "initial"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(edit, "LAB", Path(tmp) / "lab"),
            patch.object(edit.argument_map, "ROOT", Path(tmp) / "names"),
            patch.object(edit.stop_map, "ROOT", Path(tmp) / "commands"),
            patch.object(edit.argument_map, "meta", return_value=common),
            patch.object(edit.stop_map, "meta", return_value=common),
        ):
            for mod, key in ((edit.argument_map, "teacher"), (edit.stop_map, "stop")):
                write(
                    mod.ROOT / str(seed) / "scan.json",
                    {"meta": common, "arms": {key: {"edit": [[1, 2, 0.4]]}}},
                )
                p = edit.LAB / study.model(seed, key)
                write(p / "argument.json", edit.spec(seed, key))
                write(p / "export.json", {"digest": key})
            combo = edit.spec(seed, "both")
            self.assertEqual(combo["model"], "stop")
            self.assertEqual(combo["edit"], edit.spec(seed, "teacher")["edit"])
            name = study.model(seed, "both")
            write(edit.LAB / name / "argument.json", combo)
            measurements = {"digest": "out", "scores": [2.0], "boundary": [1.0]}
            write(edit.LAB / name / "validation.json", measurements)
            with patch.object(
                edit,
                "validate",
                side_effect=lambda engine, k: torch.tensor(
                    [1.0 if k == "stop" else 2.0]
                ),
            ):
                edit.verify(name, None, "out")
                write(
                    edit.LAB / name / "validation.json",
                    {**measurements, "boundary": [1.1]},
                )
                with self.assertRaisesRegex(RuntimeError, "Reload"):
                    edit.verify(name, None, "out")
            write(edit.LAB / study.model(seed, "teacher") / "argument.json", {})
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                edit.spec(seed, "both")

    def test_composition_schedule(self):
        from campaign import plan
        from reasoning_guard import job as guard
        from width_study import SEEDS

        jobs = list(plan())
        for seed in SEEDS:
            for arm, kind in study.COMPOSE.items():
                build, check, tools = study.edits(seed, [arm])
                for step in (build, check, tools, guard(study.model(seed, arm))):
                    self.assertEqual(jobs.count(step), 1)
                for key in ("stop", kind):
                    single = study.job(study.model(seed, key))
                    self.assertIn(single.marker, build.requires)
                    self.assertLess(jobs.index(single), jobs.index(build))
