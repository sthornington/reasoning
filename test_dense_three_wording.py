import unittest
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import dense_three_wording_report as r
import memory_watch
import teacher_cache
from skills_probe import digest

t = r.trial
d = r.data


class Wording(unittest.TestCase):
    def test_matching(self):
        qs = d.questions()
        a, b = (qs[d.section(p)] for p in d.PANELS)
        self.assertEqual(d.prior.pairs(a), d.prior.pairs(b))
        self.assertEqual(len(a), 1536)
        self.assertTrue(
            all(
                x.prompt != y.prompt and x.answer == y.answer
                for x, y in zip(a, b, strict=True)
            )
        )
        flipped = qs.copy()
        flipped[-1] = flipped[-1]._replace(answer="illegal")
        with self.assertRaises(ValueError):
            d.check_pairs(flipped)
        with self.assertRaises(ValueError):
            d.check_pairs(qs[1:] + [qs[0]])

    def test_independent_conditions(self):
        # Check both threshold sides, both rules and both graphs.
        names = ["A111", "M222", "Y333", "W444", "Z555", "U666"]
        nums = 45, 20, [41, 42], [46, 47]
        for kind in d.prior.panel.FAMILIES:
            for query in (0, 1):
                for direction in (0, 1):
                    for panel in d.PANELS:
                        facts, ask, gold = d.describe(
                            panel,
                            kind,
                            names,
                            nums,
                            [0, 1],
                            [1, 2, 3, 0],
                            query,
                            direction,
                        )
                        self.assertEqual(gold, query == direction)
                        self.assertIn(["B111", "G444"][query], ask)
                        self.assertNotIn("A111", facts)

    def test_scores(self):
        gold = [[q.uid, q.answer, 1, True, None] for q in d.questions()]
        result = r.by_wording(gold)
        self.assertEqual(
            [len(result[r.JOINT][k]) for k in r.UNITS], [1536, 768, 768, 384, 128]
        )
        gold[0][3] = False
        gold[d.prior.N + 1][3] = False
        scores = r.by_wording(gold)
        self.assertEqual(len(scores[r.JOINT]["answer"]), 1534)
        self.assertEqual(len(scores[d.SHIFT]["answer"]), 1535)
        self.assertEqual(len(scores[d.PLAIN]["answer"]), 1535)
        self.assertTrue(len(scores[r.JOINT]["both"]) < 384)

    def test_control_semantics(self):
        self.assertEqual(r.reference(t.BASE), "spared26-untouched")
        for a in t.ORDER[1:-1]:
            cut, method = t.identity(a)
            self.assertEqual(t.identity(r.reference(a)), (cut, t.RAW))
            self.assertEqual(t.models.model(cut, method), cut)
            self.assertEqual(t.stage(d.SHIFT).gain.head(a), t.models.head(cut, method))
        with self.assertRaises(ValueError):
            t.identity("unknown")
        self.assertEqual(t.models.model(*t.identity(t.RESET)), t.BASE)
        self.assertEqual(t.stage(d.PLAIN).gain.RESET, t.RESET)

    def test_runtime_buffers(self):
        for p in d.PANELS:
            z = t.stage(p)
            with (
                patch.object(
                    Path, "read_text", autospec=True, return_value="decode"
                ) as log,
                patch.object(
                    t.models.parent.base.prior.runner, "memory", return_value=(1, 2, 3)
                ) as reader,
            ):
                self.assertEqual(z.buffers(p, t.BASE), (1, 2, 3))
                log.assert_called_once_with(
                    t.marker(p, t.BASE).with_suffix(".log"), errors="replace"
                )
                reader.assert_called_once_with("decode")

    def test_blocked_donor(self):
        with patch.object(d, "checked", return_value=[[1, 17, 850]] * d.N):
            for p in d.PANELS:
                seq = t.inputs(p)
                self.assertEqual(len(seq), 1536)
                self.assertTrue(all(x == [0, 0, 1, 17, 850] for x in seq))
        self.assertIn(
            'check(!b.patch,"External signal forbidden");',
            t.runner.program(t.runner.LOGIC),
        )

    def test_schedule(self):
        tasks = list(t.trials())
        self.assertEqual(len(tasks), 24)
        self.assertEqual(t.frozen(), [j.marker for j in tasks])
        self.assertEqual(len(set(t.frozen())), len(tasks))
        self.assertIn(d.DEST, t.long_job().requires)
        self.assertTrue(set(t.frozen()) <= set(t.long_job().requires))
        self.assertEqual(t.deliberation().marker(t.slower.EXAM), t.DEST)
        self.assertTrue(all(x.marker in y.requires for x, y in pairwise(tasks)))
        self.assertTrue(
            all(t.marker(p, t.RESET) in set(r.milestones()) for p in d.PANELS)
        )

    def test_teacher_alignment(self):
        qs = d.questions()
        rows = [[digest((d.s.SYSTEM, q.prompt)), q.answer, 1, True] for q in qs]
        req = t.deliberation().prompts
        with patch.object(d, "reference") as ref:
            ref.return_value.checked.return_value = {"rows": rows}
            with patch.object(t, "DEST", Path("ignored-nonexistent-file")):
                ts = r.teachers()
            self.assertEqual(len(ts["direct"][r.JOINT]["all"]), 128)
            self.assertEqual(len(req(t.slower.EXAM)), 3072)
            rows[0], rows[1] = rows[1], rows[0]
            with self.assertRaises(ValueError):
                r.teachers()
        req.cache_clear()


class NativeMemory(unittest.TestCase):
    def test_native_worker_only(self):
        with (
            patch.object(teacher_cache, "release", return_value=0) as release,
            patch.object(teacher_cache, "unused", return_value=teacher_cache.START),
            patch.object(memory_watch.sys, "prefix", "/tmp/other"),
        ):
            memory_watch.prepare_student(["dense_three_wording_trial.py"])
            release.assert_not_called()
            with patch.object(memory_watch.sys, "prefix", ".local/research-tools"):
                memory_watch.prepare_student([])
                memory_watch.prepare_student(["unrelated.py"])
                release.assert_not_called()
                memory_watch.prepare_student(["dense_three_wording_trial.py"])
                release.assert_called_once_with(Path(".local/results/inquiry"))
