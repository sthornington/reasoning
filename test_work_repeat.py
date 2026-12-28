"""Independent cases use the same controller, with checked prompts and budgets."""

import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import work_repeat as r
from answer_reserve import Reply
from skills_probe import digest

live = r.live


class Replication(unittest.TestCase):
    def test_timeouts_and_finished_misses_are_disjoint(self):
        cases = r.panel()[0][:6]

        def replies():
            return {
                "digest": digest(cases),
                "rows": [
                    {
                        "uid": q.uid,
                        "domain": q.domain,
                        "pred": q.answer,
                        "done": True,
                        "length": 5,
                        "correct": True,
                    }
                    for q in cases
                ],
            }

        teacher, candidate = replies(), replies()
        for i in (0, 1):
            teacher["rows"][i].update(pred="", done=False, length=768, correct=False)
        teacher["rows"][3].update(pred="wrong", correct=False)
        self.assertEqual(
            r.deadlines(cases, teacher, candidate, 768), [3, 1, 2, 1, 1, 1, 1]
        )
        self.assertRaises(ValueError, r.deadlines, cases, teacher, candidate, 1024)

    def test_new_instances(self):
        qs, games = r.panel()
        self.assertEqual([sum(q.domain == k for q in qs) for k in r.DOMAINS], [16] * 7)
        self.assertEqual(len(games), 12)
        self.assertFalse({q.prompt for q in qs} & {q.prompt for q in live.fresh()})
        self.assertEqual(len({(b, m) for b, m, t in games}), 12)
        self.assertNotEqual(digest(games), digest(live.layouts()))
        self.assertEqual(len(r.FILES), len(set(r.FILES)))
        for job in r.trials(r.FILES):
            self.assertIn(r.INPUTS, job.requires)
            self.assertIn(r.z.marker(job.command[-1]), job.requires)

    def test_interval_samples_within_family(self):
        cases = r.panel()[0][::2]
        wins = {x.uid.rsplit("-", 1)[0] for x in cases if x.domain == "balance"}
        self.assertEqual(r.paired_interval(set(), wins), ["+8", "+8 to +8"])
        self.assertEqual(r.paired_interval(wins, wins), ["+0", "+0 to +0"])
        self.assertRaises(ValueError, r.paired_interval, {"foreign"}, wins)

    def test_panel_replay_and_rejection(self):
        qs, games = r.panel()
        prompts = live.pr.prompts(qs, games)
        ids = [[i] for i in range(len(prompts))]
        lookup = dict(zip(prompts, ids, strict=True))
        plan = {
            "role": "teacher",
            "mode": "ordinary",
            "batch": 24,
            "inputs": digest((prompts, ids)),
            "cases": digest(qs),
            "layouts": digest((live.GAME, games)),
        }
        expected = {q.prompt: q.answer for q in qs}

        @contextmanager
        def runner(plan):
            yield lambda group: [
                Reply(expected.get(q, "?"), 10, True, "native") for _, q in group
            ]

        with TemporaryDirectory() as directory, patch.object(live, "runner", runner):
            file = Path(directory) / "data.json"
            self.assertRaises(
                ValueError, live.run_plan, file, plan, panel_inputs=(qs, games, {})
            )
            self.assertRaises(
                ValueError,
                live.run_plan,
                file,
                plan,
                panel_inputs=(qs[::-1], games, lookup),
            )
            live.run_plan(file, plan, panel_inputs=(qs, games, lookup))
            data = r.read(file)
            self.assertEqual(len(data["games"]), 12)
            self.assertRaises(ValueError, live.check, data, plan)
            with (
                patch.object(r, "spec", return_value=plan),
                patch.object(r, "marker", return_value=file),
            ):
                stats = r.checked("teacher")
                self.assertEqual(
                    (stats["answers"], len(stats["pairs"]), len(stats["wins"])),
                    (112, 56, 0),
                )
                self.assertEqual([len(v) for v in stats["groups"].values()], [8] * 7)
                data["games"].pop()
                data.pop("checksum")
                data["checksum"] = digest(data)
                r.write(file, data)
                self.assertRaises(ValueError, r.checked, "teacher")
