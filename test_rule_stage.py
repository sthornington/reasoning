"""Control which weights see matched prefixes and check teacher overlap."""

import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import campaign
import rule_stage as m


class Stages(unittest.TestCase):
    def test_classification_and_missing_answer(self):
        for panel in m.PANELS.values():
            qs = panel.questions()
            truth = [q.answer for q in qs]
            self.assertEqual(m.classify(qs, truth), ["right"] * 144)
            swapped = [truth[i ^ 1] for i in range(144)]
            self.assertEqual(m.classify(qs, swapped), ["partner"] * 144)
            other = next(
                n for n in m.s.f.names.roles(qs[0].prompt) if n not in truth[:2]
            )
            self.assertEqual(m.classify(qs[:2], ["", other]), ["invalid", "other"])
            self.assertRaises(ValueError, m.classify, [qs[0], qs[3]], truth[:2])
            self.assertRaises(ValueError, m.classify, qs[:3], truth[:3])

    def test_writer_is_fixed_across_readers_and_prefix_is_not_saved(self):
        qs = m.s.questions()
        prompts = [[1, 100 + i, 34] for i in range(144)]
        drafted = []
        inputs = {k: [] for k in m.FILES}

        @contextmanager
        def server(key, sha, log):
            self.assertEqual(sha, "file-" + key)
            yield key, key

        def work(engine, direct, ids):
            drafted.append(engine)
            offset = 300 if engine == m.BASE else 500
            size = 102 if engine == m.BASE else 99
            return [[offset + i] * (size - i % 2) for i in range(144)], [
                q.answer for q in qs
            ]

        def finish(direct, ids, *, replay):
            inputs[direct].append((ids, replay))
            return [q.answer for q in qs]

        with (
            patch.object(m.cross, "server", server),
            patch.object(m.cross, "draft", work),
            patch.object(m.cross, "complete", finish),
        ):
            data = m.trial(
                {"files": {k: "file-" + k for k in m.FILES}}, qs, prompts, Path(".")
            )
        m.validate(data)
        self.assertEqual(drafted, list(m.FILES))
        self.assertEqual(inputs[m.BASE], inputs[m.EDIT])
        cases = inputs[m.BASE]
        self.assertEqual(len(cases), 8)
        self.assertTrue(cases[0][1])
        self.assertEqual(cases[0][0], cases[-1][0])
        for i in range(144):
            for item, token, size in [
                (1, 300 + i, 96),
                (2, 500 + i, 96),
                (3, 300 + i, 98),
                (4, 500 + i, 98),
                (5, 300 + (i ^ 1), 98),
                (6, 500 + (i ^ 1), 98),
            ]:
                self.assertEqual(
                    cases[item][0][i],
                    prompts[i] + [token] * size + m.r.live.reserve.END,
                )
        self.assertRaises(ValueError, m.validate, {**data, "private": prompts})
        data["readers"][m.BASE]["matched"][m.EDIT][0] = "unexpected"
        self.assertRaises(ValueError, m.validate, data)

    def test_gains_do_not_credit_a_pair_the_teacher_missed(self):
        correct = ["right"] * 12
        teacher = correct[:]
        teacher[4] = "other"
        trial = correct[:]
        trial[0] = "invalid"
        control = correct[:]
        control[2] = control[4] = "partner"
        self.assertEqual(
            m.results(teacher, control, trial), [11, 0, 1, 5, 0, 5, 4, 3, 1, 1]
        )
        self.assertRaises(ValueError, m.complete, trial[:-1], 2)

    def test_prior_live_runs_are_required_and_confirmation_is_separate(self):
        jobs = list(campaign.plan())
        self.assertEqual(set(m.PANELS), {"structure", "rewrite"})
        for name, bench in m.PANELS.items():
            job = m.job(name)
            self.assertEqual(jobs.count(job), 1)
            for k in ("teacher", *m.FILES):
                path = bench.marker(k, m.s.LONG)
                self.assertIn(path, job.requires)
                self.assertLess(
                    next(i for i, t in enumerate(jobs) if t.marker == path),
                    jobs.index(job),
                )
        self.assertRaises(ValueError, m.marker, "confirm")

    def test_recovery_requires_the_same_teacher_pair_and_same_work_length(self):
        def hits(*indices):
            return ["right" if i // 2 in indices else "other" for i in range(144)]

        a, b = m.FILES
        old = {"teacher": hits(0, 1, 2, 3), a: hits(0, 1, 2, 4), b: hits(1, 3)}
        readers = {
            a: {
                "matched": {a: hits(0, 2), b: hits(1)},
                "short": {a: hits(0, 2), b: hits(0)},
            },
            b: {
                "matched": {a: hits(0, 1, 2, 4), b: hits(1)},
                "short": {a: hits(0, 1), b: hits(0)},
            },
        }
        new = {a: hits(0, 1, 3), b: hits(2)}
        data = {"native": new, "readers": readers}
        aligned, diag, effects = m.attribution(old, data)
        self.assertTrue(aligned)
        self.assertEqual(diag["Original"], (3, 2, 2, 1, 2))
        self.assertEqual(diag["New"], (3, 1, 3, 1, 1))
        self.assertEqual(effects["matched"]["arms"], [(3, 2, 0, 2), (1, 0, 0, 0)])
        self.assertEqual(effects["matched"]["net"], 2)
        self.assertEqual(effects["short"]["arms"], [(2, 1, 0, 0), (1, 0, 0, 0)])
        readers[b]["matched"][b] = hits(0, 1)
        self.assertFalse(m.attribution(old, data)[0])
        readers[b]["matched"][b] = hits(0, 1, 2)
        self.assertFalse(m.attribution(old, data)[0])
        readers[b]["matched"][b] = hits(1)
        new[b] = hits(0, 1, 2, 3)
        self.assertFalse(m.attribution(old, data)[0])

    def test_full_work_excludes_pair_if_either_writer_finishes_early(self):
        cap = m.r.live.reserve.CAP
        lengths = [[cap] * 8 for _ in m.FILES]
        lengths[0][0] -= 1
        lengths[1][3] -= 1
        teacher = ["right"] * 7 + ["other"]
        readers = {
            reader: {
                kind: {writer: ["right"] * 8 for writer in m.FILES}
                for kind in ("partner", "matched")
            }
            for reader in m.FILES
        }
        readers[m.BASE]["matched"][m.EDIT][4] = "other"
        result = m.full_work(teacher, {"lengths": lengths, "readers": readers})
        self.assertEqual(result[0][1:], (1, 1, 1, 0, 1, 1, 0))
        self.assertEqual(result[1][1:], (1, 1, 1, 1, 1, 0, 0))
