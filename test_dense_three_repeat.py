import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import dense_three_repeat_report as report

m, f = report.m, report.f


class RepeatedEvidenceTests(unittest.TestCase):
    def test_channel_reads(self):
        for kind in m.runner.KINDS:
            src = m.runner.make(kind, False)
            self.assertIn("if(j+length>q && q+length>j) continue;", src)
            self.assertIn("if(move==role+1) q=(q+1)%n;", src)
            self.assertIn("slot=source();", src)
            self.assertNotIn("history[", m.runner.MATCHER)
        probe = m.runner.make(m.runner.LOGIC, True)
        self.assertIn("auto result=bridge.match(0);", probe)
        with self.assertRaises(ValueError):
            m.runner.make(m.runner.TOOLS, True)

    def test_bounds(self):
        good = [0.7, 0.9, 0.5, 0.75] * 4 + [5, 8]
        f.cap.validate(good, 9)
        for i, bad in ((0, 0.4), (1, 1.2), (3, float("nan")), (16, 2.5), (17, 9)):
            with self.assertRaises(ValueError):
                f.cap.validate(good[:i] + [bad] + good[i + 1 :], 9)

    def test_fit_preserves_sign_and_separation(self):
        rng = np.random.default_rng(78231)
        x = rng.normal(size=(96, 16))
        x[:, 3] = 0.8
        x[:, 13] = 0.2
        y = rng.normal(size=(96, 7))
        y[:, 0], y[:, 1] = 2 * x[:, 2] + 1, -3 * x[:, 9] + 2
        rows = f.learn(x, y)
        self.assertEqual(set(rows), set(f.TRAINED))
        self.assertEqual(rows[f.EXACT].shape, (2, 9))
        for i in range(2):
            v = rows[f.EXACT][i]
            np.testing.assert_allclose(
                x[:, 8 * i : 8 * i + 8] @ v[:8] + v[-1], y[:, i], atol=0.02
            )
        moved = x.copy()
        moved[:, :8] *= 2
        for k, w in f.learn(moved, y).items():
            np.testing.assert_array_equal(w[1], rows[k][1])
        with self.assertRaises(ValueError):
            f.learn(x[:-1], y)

    def test_date_space_is_separate(self):
        import tokenizers

        seqs = {
            " FACT Ravenbrook": [19267, 4061, 7, 8],
            " ": [10],
            " WEB 1991-03": [1488, 34112, 10, 1, 9, 9, 1, 20, 0, 3],
        }
        fake = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=seqs[s]))
        panel = [
            {"gold": "FACT Ravenbrook" if i < 4 else "WEB 1991-03"} for i in range(8)
        ]
        states = np.zeros((16, 18))
        states[:, 17] = 3
        prompts = [[0, 0, 7, 8, 10, 1, 9, 9, 1, 20, 0, 3]] * 16
        with (
            patch.object(tokenizers.Tokenizer, "from_file", return_value=fake),
            patch.object(f.d.panel.data.d.c.s, "tokenizer_path", return_value=m.ROOT),
            patch.object(f.d.panel, "exam", return_value=panel),
            patch.object(f.d, "inputs", return_value=prompts),
            patch.object(f.d, "TRAIN", 0),
            patch.object(f.d, "HELD", 8),
        ):
            self.assertEqual(f.locations(states), [[8, 4], [8, 4]])
            states[4, 17] = 2
            self.assertEqual(f.locations(states), [[8, 4], [8, 3]])

    def test_replacement_and_controls(self):
        src = bytearray(957492)
        struct.pack_into("<i", src, f.old.POLICY, 7)
        struct.pack_into("<ii", src, len(src) - f.TAIL, *f.old.SITES)
        rows = {
            k: struct.pack("<18f", *([i + 0.5] * 18)) for i, k in enumerate(f.TRAINED)
        }
        out = f.install(bytes(src), rows)
        self.assertEqual(set(out), set(f.EDITS))
        for k, code in zip(f.EDITS, [10, 10, 10, 11, 12], strict=True):
            self.assertEqual(len(out[k]), 935020)
            self.assertEqual(struct.unpack_from("<i", out[k], f.old.POLICY)[0], code)
            self.assertEqual(out[k][-72:], rows.get(k, rows[f.EXACT]))
        with self.assertRaises(ValueError):
            f.install(bytes(src), dict.fromkeys(f.TRAINED, rows[f.EXACT]))

    def test_separate_trials(self):
        self.assertTrue(set(report.milestones()).isdisjoint(report.old.milestones()))
        self.assertEqual(m.model.old.ROUTE, m.old.LABEL)
        self.assertEqual(m.trial.fit.ORDER, f.ORDER)
        self.assertEqual(m.sessions.engine.ORDER, f.ORDER)
        self.assertIsNot(m.old.model, m.model)
        self.assertIsNot(m.old.runner, m.runner)
        for c in f.a.CUTS:
            self.assertEqual(f.head(c, f.RESET), m.old.head(c, m.old.LABEL))
            self.assertEqual(
                m.trial.stage(c).runner.EXE, m.runner.native(m.runner.LOGIC).EXE
            )
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 17)
            self.assertEqual(jobs[6].marker, m.trial.marker(c))
            self.assertEqual(jobs[13].marker, m.sessions.engine.marker(c))
            self.assertIn(m.old.trial.marker(c), jobs[0].requires)
            self.assertIn(m.old.sessions.engine.marker(c), jobs[7].requires)
            self.assertTrue(
                all(
                    j.marker.is_relative_to(m.ROOT) and m.SCRIPT.name in j.command
                    for j in jobs
                )
            )

    def test_transfer_uses_the_existing_files(self):
        t = report.replicate
        for c in f.a.CUTS:
            jobs = list(t.jobs(c))
            self.assertEqual(len(jobs), len(f.ORDER))
            self.assertEqual(jobs[-1].marker, t.marker(c))
            self.assertNotEqual(t.marker(c), t.earlier.marker(c))
            self.assertEqual(t.earlier.ORDER[0], "omit")
            self.assertIn(t.earlier.marker(c), jobs[0].requires)
            self.assertIn(m.trial.marker(c), jobs[0].requires)
            for a, j in zip(f.ORDER, jobs, strict=True):
                self.assertEqual(t.study.stage(c).gain.head(a), f.head(c, a))
                self.assertTrue(j.marker.is_relative_to(t.study.ROOT))
                self.assertEqual(j.command[-3:], (t.SCRIPT.name, c, a))

    def test_month_summary(self):
        t = report.replicate
        qs = t.data.examples(["Name" + str(k) for k in range(24)])
        records = {"rows": [(0, q["gold"], 1, True) for q in qs]}
        raw = [([2], q["gold"]) for q in qs]
        with (
            patch.object(t, "verify"),
            patch.object(
                t.data, "teacher", return_value=SimpleNamespace(checked=lambda: records)
            ),
            patch.object(t.data, "exam", return_value=qs),
            patch.object(
                t.study,
                "stage",
                return_value=SimpleNamespace(checked=lambda p, a: (raw, [], 3.4, 71.0)),
            ),
        ):
            lines = report.transfer(f.a.CUTS[0])
            self.assertIn(
                "| match | First | 96 | 96 | 96 | 576 | 576 | 576 | 0 | 0 | 0 |", lines
            )
            self.assertIn("| residual | 1152 | 1152 | 1152 | 0 | 0 | 0 |", lines)
