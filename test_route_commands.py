import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import route_commands as c


class CommandChecks(unittest.TestCase):
    def test_exact_replay_and_one_change_at_a_time(self):
        items = c.prompts()
        self.assertEqual(len(items), 192)
        for i, q in enumerate(c.cases()):
            entries = [t for t in items if t.uid == q["uid"]]
            self.assertEqual(len(entries), 8)
            for card in (False, True):
                block = {p.condition: p for p in entries if p.card == card}
                original = block["Original", True]
                self.assertEqual(original.system, c.SYSTEM)
                history = c.CARDS[i // 2] + "\n" if card else ""
                self.assertEqual(
                    original.user, q["q"] + "\n" + history + "Next action?"
                )
                self.assertEqual({v.user for v in block.values()}, {original.user})
                self.assertEqual(
                    {v.gold for v in block.values()},
                    {("WEB " + q["month"]) if card else ("FACT " + q["name"])},
                )
                for title in c.FORMS:
                    self.assertEqual(
                        block[title, True].system.replace(c.SAMPLE, ""),
                        block[title, False].system,
                    )

    def test_unknown_fields_do_not_count_as_a_success(self):
        p = c.prompts()[0]
        for text, k in (
            ("FACT", "missing"),
            (p.gold, "exact"),
            (p.gold + " extra", "extra"),
            ("FACT ?", "operand"),
            ("WEB ?", "other"),
        ):
            self.assertEqual(c.classify(p, text, True), k)
            self.assertEqual(c.classify(p, text, False), "cut")

    def test_pairing_and_snapshot(self):
        items = c.prompts()
        packet = {
            "source": "id",
            "prompts": c.digest((items, c.LIMIT)),
            "codes": ["exact"] * len(items),
        }
        packet["codes"][2] = "missing"
        with (
            TemporaryDirectory() as folder,
            patch.object(c, "BASE", Path(folder)),
            patch.object(c, "identity", return_value="id"),
        ):
            c.write(c.file("base"), packet)
            results = c.report()
            self.assertIn(
                "| Starting student | Original | No | FACT | 23 | 1 | 0 | 0 | 0 | 0 | 23 | 11 |",
                results,
            )
            self.assertIn(
                "| Starting student | Add example | Original | Yes | 1 / 0 | 0 / 0 |",
                results,
            )
            for bad in (
                dict(packet, source="unknown"),
                dict(packet, codes=["exact"]),
                dict(packet, prompts="different"),
            ):
                with self.assertRaises(ValueError):
                    c.summarize(bad, "id")

    def test_queue_uses_checked_sources(self):
        from campaign import plan

        all_tasks = {t.key: t for t in plan()}
        for j in c.jobs():
            self.assertEqual(j, all_tasks[j.key])
            if j.key.endswith("-teacher"):
                self.assertEqual(j.command[0], "./vllm-run")
            else:
                self.assertEqual(j.command[0], "./torch-run")
                self.assertEqual(len(j.requires), 1)


class InteractiveControls(unittest.TestCase):
    def test_equal_totals_can_hide_different_successes(self):
        import route_interactive as study

        groups = {}
        for index, k in enumerate(study.instructions()):
            rows = [
                {"uid": x["uid"], "correct": i in (0, 1, index + 2)}
                for i, x in enumerate(c.cases())
            ]
            groups[k] = {"independent": {"rows": rows}}
        always, changed, pairs = study.stability(groups)
        self.assertEqual((always, pairs), ({"0-0", "0-1"}, {"0"}))
        self.assertEqual(len(changed), 4)
        self.assertEqual(
            study.comparison({"0-0", "0-1"}, {"1-0", "1-1"})[:4], (0, 2, 2, "+0.00")
        )
        del groups[study.STANDARD]
        with self.assertRaises(ValueError):
            study.stability(groups)

    def test_exact_evidence_and_full_replay(self):
        import route_interactive as study

        with (
            TemporaryDirectory() as folder,
            patch.object(study, "ROOT", Path(folder) / "trial"),
            patch.object(study, "OUT", Path(folder)),
            patch.object(study.trial, "identity", return_value="fp"),
        ):
            rows = [
                {
                    "uid": x["uid"],
                    "facts": True,
                    "history": "card\nreport\n",
                    "web": True,
                    "done": True,
                    "correct": True,
                }
                for x in c.cases()
            ]
            c.write(
                study.OUT / "teacher/independent.json",
                {"digest": "original", "rows": rows},
            )
            for key in ("base", "teacher"):
                cfg = study.setup(key)
                path = study.ROOT / key
                c.write(path / "plan.json", cfg)
                for k, system in study.instructions().items():
                    record = {
                        "digest": "original"
                        if system == c.SYSTEM
                        else c.digest(system),
                        "rows": rows,
                    }
                    for mode in study.MODES:
                        c.write(path / k / (mode + ".json"), record)
                runs = study.verify(key, cfg)
                c.write(study.done(key), {"plan": cfg, "results": c.digest(runs)})
            self.assertIn(
                "| Starting student | Compact | plain | 0 | 24 | 24 | 12 | 24 | 0 | 0 | 24 | 0 | 12 |",
                study.report(),
            )
            f = study.ROOT / "base" / "Compact-plain" / "independent.json"
            original = study.read(f)
            for bad in (
                dict(original, digest="other"),
                dict(original, rows=rows[::-1]),
                dict(original, rows=[dict(rows[0], facts=False), *rows[1:]]),
            ):
                c.write(f, bad)
                with self.assertRaises(ValueError):
                    study.report()

    def test_command_jobs_do_not_repeat_sources(self):
        import route_interactive as study
        from campaign import plan

        items = list(plan())
        self.assertEqual(len({j.marker for j in items}), len(items))
        for j in study.jobs():
            self.assertIn(j, items)
            self.assertIn(study.OUT / "teacher/independent.json", j.requires)
            if j.key.endswith("-q4"):
                self.assertEqual(j.command[:2], ("flock", ".local/gpu.lock"))
                self.assertIn("memory_watch.py", j.command)
                self.assertEqual(len(j.requires), 3)
            if j.key.endswith("-bf16"):
                self.assertEqual(j.command[:2], ("flock", ".local/gpu.lock"))
                source = j.key.removeprefix("route-interactive-").replace(
                    "-bf16", "-q4"
                )
                self.assertIn(study.done(source), j.requires)
        source = study.suffix.done(c.FIT, study.suffix.FMT)
        tasks = {task.key: task for task in items}
        for mode in ("direct", "deliberating"):
            for fmt in ("Q4_K_M", "BF16"):
                task = tasks[f"reason-gguf-{study.model(c.FIT)}-{fmt}-{mode}"]
                self.assertIn(source, task.requires)

    def test_bf16_parent_identity(self):
        import route_interactive as study

        with (
            patch.object(study, "read", return_value={"digest": "snapshot"}),
            patch.object(study.suffix, "checked"),
            patch.object(
                study.suffix,
                "spec",
                return_value={
                    "weights": {"bf16": "parent", "source": "fit", "parameters": 3}
                },
            ),
            patch.object(study.suffix, "export_info") as export,
        ):
            parent = {"source": "fit", "parameters": 3, "sha256": "parent"}
            export.return_value = parent
            self.assertEqual(study.setup("fit-bf16")["weights"], parent)
            for change in ({"sha256": "wrong"}, {"parameters": 2}, {"source": "other"}):
                export.return_value = dict(parent, **change)
                with self.assertRaises(ValueError):
                    study.setup("fit-bf16")

    def test_standalone_requires_matching_file(self):
        from types import SimpleNamespace

        import route_interactive as study

        with TemporaryDirectory() as tmp, patch.object(study, "LAB", Path(tmp)):
            path = (
                Path(tmp)
                / study.model("base")
                / "portable"
                / (study.suffix.FMT + ".gguf")
            )
            path.parent.mkdir(parents=True)
            path.write_bytes(b"test")
            config = {"weights": {"bytes": 4}, "model": "wrong"}
            with self.assertRaises(RuntimeError):
                study.standalone("base-q4", config)
            with (
                patch.object(study, "ROOT", Path(tmp)),
                patch.object(study, "server") as server,
                patch.object(study, "check_template"),
                patch.object(study, "compare") as compare,
            ):
                (Path(tmp) / "base-q4").mkdir()
                config.update(model=study.checksum(path), slots=24)
                client = SimpleNamespace()
                server.return_value.__enter__.return_value = client
                compare.side_effect = lambda *args: path.write_bytes(b"edit")
                with self.assertRaises(RuntimeError):
                    study.standalone("base-q4", config)
                compare.assert_awaited_once_with(client, "base-q4", config)

    def test_standalone_run_never_constructs_a_native_worker(self):
        import route_interactive as study

        with (
            TemporaryDirectory() as tmp,
            patch.object(study, "ROOT", Path(tmp)),
            patch.object(study, "setup", return_value={"source": "q4"}),
            patch.object(study, "verify", return_value={}),
            patch.object(study, "standalone") as standalone,
            patch.object(
                study, "model", side_effect=AssertionError("Unexpected native lookup")
            ),
            patch.object(study, "run_session") as session,
        ):
            for key in study.PORTABLE:
                study.run(key)
                standalone.assert_called_with(key, {"source": "q4"})
                self.assertTrue(study.done(key).is_file())
            session.assert_not_called()
