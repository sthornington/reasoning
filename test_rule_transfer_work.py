from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import rule_transfer_work as w


class Longer(TestCase):
    def test_signed_uses_its_own_parent_and_replay(self):
        parent, *arms, again = w.PROJECTION
        self.assertEqual(arms, list(w.trial.contrast.ARMS))
        self.assertEqual(w.files(again), w.files(parent))
        self.assertEqual(w.source(again), w.source(parent))
        self.assertNotEqual(w.files(again), w.files(w.REPLAY))
        for key in arms:
            self.assertIn(w.marker(parent), w.job(key).requires)
            self.assertIn(w.marker(key), w.job(again).requires)
            self.assertEqual(
                w.files(key), (w.trial.contrast.model(key), w.trial.contrast.path(key))
            )

    def test_local_uses_matching_packed_model_and_reloads_parent(self):
        local = w.trial.local
        self.assertEqual(w.files(w.REPLAY), w.files(local.PARENT))
        self.assertEqual(w.source(w.REPLAY), w.source(local.PARENT))
        for name in local.ARMS:
            self.assertIn(w.marker(name), w.job(w.REPLAY).requires)
            self.assertIn(w.marker(local.PARENT), w.job(name).requires)
            self.assertEqual(w.files(name), (local.model(name), local.path(name)))
        name = local.ARMS[0]
        plan = dict.fromkeys(("runtime", "batch", "sources", "first", "second"), "same")
        ref = {**plan, "budget": 768, "mode": w.work.MODE, "model": "full"}
        direct = dict(
            plan, model="small", adapter="high", widths=[5], mode="direct", budget=24
        )
        files = {name: {"model": "small", "sha256": "high", "widths": [5]}}
        with patch.object(local, "records", return_value={"files": files}):
            self.assertEqual(w.prepare(name, direct, ref)["budget"], 768)
            for key in ("model", "adapter", "widths"):
                self.assertRaises(
                    ValueError, w.prepare, name, {**direct, key: None}, ref
                )

    def test_only_change_mode_and_budget(self):
        plan = dict.fromkeys(
            ("runtime", "batch", "sources", "first", "second", "model"), "same"
        )
        ref = {**plan, "budget": 768, "mode": w.work.MODE}
        direct = {**plan, "budget": 24, "mode": "direct", "adapter": "abc"}
        out = w.prepare("during", direct, ref)
        self.assertEqual(out["mode"], "deliberating")
        self.assertEqual(out["budget"], 768)
        self.assertEqual(out["adapter"], "abc")
        for key in plan:
            self.assertRaises(
                ValueError, w.prepare, "plain", {**direct, key: "different"}, ref
            )
        self.assertRaises(ValueError, w.prepare, w.RESET, direct, ref)
        self.assertRaises(ValueError, w.prepare, "plain", direct, {**ref, "budget": 24})
        self.assertRaises(ValueError, w.marker, "unregistered")

    def test_same_mode_reaches_both_evaluators_and_generator(self):
        live = w.trial.live
        tools = live.c.g
        modes = []

        def student(_client, mode, batch):
            modes.append(mode)
            return SimpleNamespace(engine=SimpleNamespace(calls=[(42, 0.02)]))

        async def evaluate(_student, mode):
            modes.append(mode)
            return []

        with (
            TemporaryDirectory() as d,
            patch.object(tools.e, "server", return_value=nullcontext(None)),
            patch.object(tools.e.pr, "check_template"),
            patch.object(tools.e, "Student", side_effect=student),
            patch.object(tools.t.task, "evaluate", evaluate),
            patch.object(tools, "evaluate", evaluate),
            patch.object(live.criterion.t, "budgets", return_value={}),
        ):
            cfg = {"mode": w.work.MODE, "batch": 8, "budget": 768, "adapter": None}
            args = ("case", "direct", None, cfg, None, Path(d) / "log")
            live.collect(*args, mode=w.work.MODE)
            self.assertEqual(modes, [w.work.MODE] * 4)
            cfg["budget"] = 24
            self.assertRaises(ValueError, live.collect, *args, mode=w.work.MODE)
            cfg["mode"] = "direct"
            live.collect(*args)
            self.assertEqual(modes[4:], ["direct"] * 4)

    def test_no_direct_record_as_rollback(self):
        jobs = [w.job(k) for k in w.ARMS]
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for key, job in zip(w.ARMS, jobs, strict=True):
            self.assertIn(w.source(key), job.requires)
            self.assertIn(w.work.marker("repeat"), job.requires)
            self.assertTrue(set(w.work.job("repeat").requires) <= set(job.requires))
            if key != w.RESET:
                self.assertIn(job.marker, jobs[-1].requires)

        def data():
            return {
                k: {"rows": [{"uid": i, "actions": [i]} for i in range(n)]}
                for k, n in (("first", 96), ("second", 144))
            }

        a, b = data(), data()
        self.assertEqual(w.replay_count(a, b), 0)
        b["first"]["rows"][4]["actions"] = [0]
        self.assertEqual(w.replay_count(a, b), 1)
        b["second"]["rows"].reverse()
        self.assertRaises(ValueError, w.replay_count, a, b)

    def test_narrow_uses_verified_width_and_separate_rollback(self):
        narrow = w.trial.narrow
        reference = dict.fromkeys(
            ("runtime", "batch", "sources", "first", "second"), "same"
        )
        old = {
            **reference,
            "model": "cut",
            "mode": "direct",
            "budget": 24,
            "widths": [narrow.cut.WIDTH] * len(narrow.LAYERS),
        }
        ref = {**reference, "mode": w.work.MODE, "budget": 768, "model": "full"}
        with patch.object(narrow.cut, "checked", return_value={"sha256": "cut"}):
            for arm in w.NARROW:
                edit = arm not in ("bare", w.trial.NARROW_RESET)
                plan = {**old, "adapter": "repair" if edit else None}
                cfg = w.prepare(arm, plan, ref)
                self.assertEqual(cfg["model"], "cut")
                self.assertEqual(cfg["budget"], 768)
                self.assertEqual(
                    w.files(arm), (narrow.MODEL, narrow.path(arm) if edit else None)
                )
                self.assertIn(w.marker("during"), w.job(arm).requires)
                if edit:
                    self.assertIn(w.marker("bare"), w.job(arm).requires)
                for wrong in (
                    {"model": "full"},
                    {"widths": [8448] * 26},
                    {"adapter": None if edit else "repair"},
                ):
                    self.assertRaises(
                        ValueError, w.prepare, arm, {**plan, **wrong}, ref
                    )
        self.assertTrue(
            {w.marker(k) for k in narrow.ARMS}
            <= set(w.job(w.trial.NARROW_RESET).requires)
        )

    def test_narrow_replay_fails_closed(self):
        doc = {
            "config": {},
            "data": {"first": {"seconds": 1}, "second": {"seconds": 1}, "buffers": {}},
        }
        doc["digest"] = w.digest(doc["data"])
        with (
            patch.object(w, "read", return_value=doc),
            patch.object(w, "config", return_value={}),
            patch.object(w, "score", return_value={}),
            patch.object(w, "replay_count", return_value=1),
        ):
            self.assertRaisesRegex(
                ValueError, "rollback", w.checked, w.trial.NARROW_RESET
            )
