"""Check the live policy sees only its available prefix and respects every answer cap."""

import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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
    def test_separate_branches(self):
        prompts = [[j, 34] for j in range(60, 65)]
        client = Stub()
        with patch(
            "portable_reasoning.cached", return_value={"direct": {}, "deliberating": {}}
        ):
            model = Portable(client, 12, "deliberating")
            direct = Portable(client, 12, "direct")
        results = generate(model, direct, prompts)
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
