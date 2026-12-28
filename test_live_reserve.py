"""Check the live policy sees only its available prefix and respects every answer cap."""

import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import live_reserve as live
from answer_reserve import BUDGET, CAP, END, LIMIT, Reply, generate
from portable_reasoning import Portable


class Stub:
    def __init__(self):
        self.calls = []

    def request(self, path, body, timeout=1):
        if path == "/detokenize":
            return {"content": " ".join(map(str, body["tokens"]))}
        ids = body["prompt"]
        n = body["n_predict"]
        self.calls.append((ids, n))
        if n == CAP:
            seqs = [
                [35, 45, 2],
                [40] * CAP,
                [70, 2],
                [49] * (CAP - 2) + [35, 46],
                [51] * CAP,
            ]
        elif n == LIMIT:
            seqs = [[47, 2], [48, 2], [111] * LIMIT]
        elif n == BUDGET - CAP:
            seqs = [[54, 2]]
        else:
            raise AssertionError("Unexpected budget")
        return [
            {
                "index": i,
                "tokens": s,
                "tokens_predicted": len(s),
                "stop_type": "eos" if s[-1] == 2 else "limit",
                "truncated": False,
            }
            for i, s in enumerate(seqs)
        ]


class Policy(unittest.TestCase):
    def test_adapter_identity(self):
        client = Mock()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "adapter.gguf"
            path.touch()
            other = Path(folder) / "other.gguf"
            other.touch()
            item = {"path": str(path), "scale": 1.0}
            client.request.return_value = [item]
            live.verify_adapter(client, path)
            client.request.assert_called_once_with("/lora-adapters")
            for records in (
                [],
                [item, item],
                [dict(item, scale=0.5)],
                [dict(item, path=str(other))],
            ):
                client.request.return_value = records
                self.assertRaises(ValueError, live.verify_adapter, client, path)
            plan = {"role": "lora-full", "adapter": "different"}
            with (
                self.assertRaisesRegex(ValueError, "Wrong adapter"),
                live.runner(plan, adapter=path),
            ):
                pass
            with self.assertRaisesRegex(ValueError, "Wrong adapter"), live.runner(plan):
                pass

    def test_adapter_cost(self):
        @contextmanager
        def fake_runner(plan, *, run_log, model_path, executable, adapter):
            self.assertEqual(model_path.name, "cut.gguf")
            self.assertEqual(adapter.name, "full.gguf")
            self.assertIsNone(executable)
            run_log.write_text(
                "CUDA0 model buffer size = 1340.0 MiB\n"
                "CUDA0 compute buffer size = 42.0 MiB\n"
                "CUDA0 KV buffer size = 1200.0 MiB\n"
                "CUDA0 LoRA buffer size = 3.66 MiB\n"
            )
            yield lambda qs: [Reply("", 20, True, "closed") for _ in qs]

        with TemporaryDirectory() as folder, patch.object(live, "runner", fake_runner):
            file = Path(folder) / "reserve.json"
            plan = {
                "role": "lora-full",
                "mode": "reserve",
                "batch": 12,
                "adapter": "full",
            }
            live.run_plan(
                file,
                plan,
                model_path=file.with_name("cut.gguf"),
                adapter=file.with_name("full.gguf"),
            )
            data = live.read(file)
            self.assertEqual(data["buffers"].pop("adapter"), 3.66)
            data.pop("checksum")
            data["checksum"] = live.digest(data)
            self.assertRaisesRegex(
                ValueError, "Missing adapter costs", live.check, data, plan
            )

    def test_separate_branches(self):
        prompts = [[j, 34] for j in range(60, 65)]
        client = Stub()
        with patch(
            "portable_reasoning.cached", return_value={"direct": {}, "deliberating": {}}
        ):
            model = Portable(client, 12, "deliberating")
            direct = Portable(client, 12, "direct")
        traces = []
        results = generate(model, direct, prompts, traces=traces)
        self.assertEqual(
            traces,
            [
                [35, 45, 2],
                [40] * CAP + END + [47, 2],
                [70] + END + [48, 2],
                [49] * (CAP - 2) + [35, 46, 54, 2],
                [51] * CAP + END + [111] * LIMIT,
            ],
        )
        self.assertEqual(
            results,
            [
                Reply("45", 3, True, "closed"),
                Reply("47", CAP + 5, True, "limit"),
                Reply("48", 7, True, "early"),
                Reply("46 54", CAP + 2, True, "closed"),
                Reply("", BUDGET, False, "limit"),
            ],
        )
        self.assertEqual(
            client.calls,
            [
                (prompts, CAP),
                ([prompts[3] + [49] * (CAP - 2) + [35, 46]], 27),
                (
                    [
                        prompts[1] + [40] * CAP + END,
                        prompts[2] + [70] + END,
                        prompts[4] + [51] * CAP + END,
                    ],
                    LIMIT,
                ),
            ],
        )
        self.assertRaises(ValueError, generate, model, direct, [[1, 35]])

    def test_control_and_games(self):
        @contextmanager
        def runner(plan):
            yield lambda qs: [Reply("", 20, True, "native") for p in qs]

        with (
            TemporaryDirectory() as folder,
            patch.object(live, "STUDY", Path(folder)),
            patch.object(live, "runner", runner),
            patch.object(
                live,
                "spec",
                return_value={"role": "teacher", "mode": "ordinary", "batch": 24},
            ),
        ):
            live.run("teacher", "ordinary")
            data = live.read(live.path("teacher", "ordinary"))
            a, b, g = live.check(data, data["plan"])
            self.assertEqual((len(a), len(b), len(g)), (224, 112, 7))
            self.assertEqual(sum(len(items) for _, items in data["calls"]), 248)
            data["rows"][0]["correct"] = True
            self.assertRaises(ValueError, live.check, data, data["plan"])

    def test_variable_width_run(self):
        @contextmanager
        def fake_runner(plan, *, run_log, model_path, executable):
            self.assertEqual(model_path.name, "mixed.gguf")
            self.assertEqual(executable, "separate-server")
            run_log.write_text(
                "CUDA0 model buffer size = 1340.0 MiB\n"
                "CUDA0 compute buffer size = 42.0 MiB\n"
                "CUDA0 KV buffer size = 1200.0 MiB\n"
            )
            yield lambda qs: [Reply("", 20, True, "closed") for _ in qs]

        with TemporaryDirectory() as folder, patch.object(live, "runner", fake_runner):
            file = Path(folder) / "reserve.json"
            plan = {"role": "allocate-move-high", "mode": "reserve", "batch": 12}
            live.run_plan(
                file,
                plan,
                model_path=Path(folder) / "mixed.gguf",
                executable="separate-server",
            )
            data = live.read(file)
            hits, pairs, _ = live.check(data, plan)
            self.assertEqual(
                (len(hits), len(pairs), len(data["games"])), (224, 112, 24)
            )
            self.assertEqual(sum(data["buffers"].values()), 2582.0)

    def test_game_stages(self):
        from live_reserve_report import game_stages

        games = [
            {"moves": "AB"[:n], "done": done, "correct": False}
            for n in range(3)
            for done in (False, True)
            for _ in range(1 + 2 * n + int(done))
        ]
        games.append({"moves": "AB", "done": True, "correct": True})
        self.assertEqual(game_stages(games), [1, 2, 3, 4, 5, 6, 1])

    def test_complete_panel_reporting(self):
        import live_reserve_report as summary

        @contextmanager
        def fake_runner(plan):
            yield lambda qs: [
                Reply(
                    "", 20, True, "native" if plan["mode"] == "ordinary" else "closed"
                )
                for _ in qs
            ]

        def fake_spec(role, mode):
            return {"role": role, "mode": mode, "batch": 12}

        with (
            TemporaryDirectory() as folder,
            patch.object(live, "STUDY", Path(folder)),
            patch.object(live, "runner", fake_runner),
            patch.object(live, "spec", side_effect=fake_spec),
        ):
            for mode in live.MODES:
                live.path("core", mode).with_suffix(".log").touch()
            with patch.object(
                live, "buffers", return_value={"KV": 1, "model": 2, "compute": 3}
            ):
                for mode in live.MODES:
                    live.run("core", mode)
                self.assertIn("No differences observed", " ".join(summary.report()))
                live.run("teacher", "ordinary")
                for role in ("wide", "mapped", "small"):
                    for mode in live.MODES:
                        live.path(role, mode).with_suffix(".log").touch()
                        live.run(role, mode)
                lines = summary.report()
                self.assertIn("| 3.22B Q4 | Arithmetic | 0 | 0 | 0 | 0 | 0 |", lines)
                self.assertIn(
                    "| 3.22B Q4 | 1.96B Q4 | ordinary | 0 | 0 | 0 | 0 | 0 | 0 |", lines
                )
                self.assertIn(
                    "| 3.43B Q4 | 3.43B mapped | reserve | 0 | 0 | 0 | 0 | 0 | 0 |",
                    lines,
                )
                self.assertNotIn(live.fresh()[0].prompt, " ".join(lines))
                from publish import live_chart

                chart = live_chart("\n".join(lines))
                self.assertIn("3.22B deadline", chart)
                self.assertIn("1.96B deadline", chart)
                self.assertIn("120B teacher", chart)
                self.assertIn("Which teacher successes survived?", chart)
                self.assertIn('<th scope="row">Logic</th>', chart)
                broken = "\n".join(lines).replace(
                    "3.22B Q4 | All pairs | 0", "3.22B Q4 | All pairs | 1"
                )
                self.assertRaises(ValueError, live_chart, broken)
                self.assertNotIn(live.fresh()[0].prompt, chart)
                self.assertEqual(live_chart(""), "")

    def test_precision_controls(self):
        import bit_deploy as d

        tests = list(live.precision_jobs())
        self.assertEqual(len(tests), 2 * len(d.ARMS))
        self.assertEqual(set(live.PRECISION), set(d.ARMS))
        for arm in d.ARMS:
            self.assertEqual(live.portable_format(arm), d.fmt(arm))
            for mode in live.MODES:
                task = next(j for j in tests if j.key == f"live-{arm}-{mode}")
                self.assertIn(live.path("teacher", "ordinary"), task.requires)
                self.assertIn(d.tool.done(d.key(arm)), task.requires)
                if mode == "reserve":
                    self.assertIn(live.path(arm, "ordinary"), task.requires)
        self.assertEqual(live.portable_format("core"), d.FMT)
        self.assertEqual(live.portable_format("small"), d.FMT)

    def test_fresh_prompts_and_dependencies(self):
        self.assertEqual(len(live.fresh()), 224)
        self.assertEqual(len(live.pr.prompts(live.fresh(), live.layouts())), 408)
        self.assertFalse(
            set(live.pr.prompts(live.fresh(), live.layouts())) & set(live.pr.prompts())
        )
        jobs = list(live.jobs())
        self.assertEqual(len(jobs), 6)
        for j in jobs[1:]:
            self.assertIn(live.INPUTS, j.requires)
        for k in ("core", "small"):
            job = next(j for j in jobs if j.key == f"live-{k}-reserve")
            self.assertIn(live.path(k, "ordinary"), job.requires)

    def test_logic_policy_prerequisites(self):
        import logic_deploy as d

        tasks = {task.key: task for task in d.jobs()}
        self.assertEqual(
            set(live.LOGIC.values()),
            {
                (source, variant)
                for source in ("parent", "small")
                for variant in (
                    "paired",
                    "ordinary",
                    "random",
                    "weak",
                    "protected",
                    "shrink",
                    "key",
                    "salvage",
                    "repeat",
                )
            },
        )
        for role, (source, arm) in live.LOGIC.items():
            self.assertEqual(live.STUDENTS[role], d.model(source, arm))
            base = "core" if source == "parent" else "small"
            self.assertRaises(ValueError, live.path, role, "ordinary")
            task = tasks["live-" + role + "-reserve"]
            self.assertIn(live.path(base, "reserve"), task.requires)
            self.assertIn(live.path("teacher", "ordinary"), task.requires)
            self.assertIn(d.path(source, arm, "reserve"), task.requires)
            self.assertIn(d.tools.done(d.key(source, arm)), task.requires)

    def test_teacher_retention(self):
        from logic_report import compare_retention

        before = {"logic": {1, 2, 4}, "game": {2}}
        after = {"logic": {1, 3, 5}, "game": {1, 2}}
        teacher = {"logic": {1, 2, 3, 6}, "game": {2}}
        self.assertEqual(
            compare_retention(before, after, teacher),
            {"logic": (1, 2, 2, 2, 1, 1), "game": (1, 0, 1, 0, 0, 0)},
        )
        self.assertRaises(ValueError, compare_retention, before, after, {})

    def test_exclusive_teacher_outcomes(self):
        from live_reserve_report import teacher_changes

        qs = live.fresh()
        names = [q.uid.rsplit("-", 1)[0] for q in qs]
        keys = list(dict.fromkeys(names))[:5]
        a, b, c, d, e = keys
        seen = set()
        records = []
        for q, uid in zip(qs, names, strict=True):
            # c has two timeouts, d has one timeout and one completed error.
            records.append(
                {
                    "uid": q.uid,
                    "correct": uid in {a, b, e},
                    "done": uid != c and (uid != d or uid in seen),
                }
            )
            seen.add(uid)
        data = {"rows": records, "games": [{"uid": "0", "done": False}]}
        rows = list(
            teacher_changes(
                "X",
                ({a, b, c, d}, {"0"}),
                ({a, d}, set()),
                ({a, b, e}, {"1"}),
                {"logic": keys},
                data,
            )
        )
        self.assertEqual(rows[0], "| X | All pairs | 4 | 2 | 1 | 1 | 2 | 1 | 1 | 1 |")
        self.assertEqual(rows[2], "| X | Switch game | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 1 |")
